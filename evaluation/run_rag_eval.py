"""Run a reproducible RAG benchmark against ContextHub's live AI/ML corpus.

The evaluator deliberately calls the same production retrieval, reranking,
document-guard, and response nodes used by the FastAPI application. It does
not alter the production RAG path or send Gemini embeddings through another
service.

Run with:
    .venv/bin/python -m evaluation.run_rag_eval
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agents.nodes.responder import generate_node
from app.agents.nodes.retriever import retrieve_node
from app.services.retrieval.pinecone_service import search_enterprise_knowledge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "ai_ml_benchmark.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "results" / "latest.json"
RAGAS_MAX_RETRIES = 3


def _load_dataset(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    samples = dataset.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Evaluation dataset must contain at least one sample.")
    return dataset


def _initial_state(question: str) -> dict[str, Any]:
    """Build the smallest valid state accepted by the production graph nodes."""
    return {
        "messages": [{"role": "user", "content": question}],
        "current_query": question,
        "documents": [],
        "plan": [],
        "status": "",
        "final_answer": "",
    }


def _unwrap_context(document: str) -> str:
    """Remove only the XML-like envelope added by the retriever node."""
    start = document.find("\n")
    end = document.rfind("\n</retrieved_document>")
    if start != -1 and end != -1:
        return document[start + 1 : end]
    return document


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 4)
    return round(
        ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower),
        4,
    )


def _source_retrieval_metrics(
    question: str, expected_sources: set[str], k: int = 5
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Measure vector-search source placement with no LLM judge involved."""
    started_at = time.perf_counter()
    results = search_enterprise_knowledge(question, limit=k)
    latency_seconds = time.perf_counter() - started_at

    first_relevant_rank = next(
        (
            rank
            for rank, result in enumerate(results, start=1)
            if result["source"] in expected_sources
        ),
        None,
    )
    hit = float(first_relevant_rank is not None)
    reciprocal_rank = 1 / first_relevant_rank if first_relevant_rank else 0.0

    return (
        {
            "hit_at_5": hit,
            "mrr_at_5": reciprocal_rank,
            "latency_seconds": latency_seconds,
        },
        [
            {
                "rank": rank,
                "source": result["source"],
                "score": round(float(result["score"]), 6),
            }
            for rank, result in enumerate(results, start=1)
        ],
    )


def _run_production_rag(question: str) -> tuple[str, list[str], float]:
    """Invoke ContextHub's existing retrieval and answer nodes without changes."""
    started_at = time.perf_counter()
    state = _initial_state(question)
    retrieval_state = retrieve_node(state)
    answer_state = {**state, **retrieval_state}
    response_state = generate_node(answer_state)
    latency_seconds = time.perf_counter() - started_at

    answer = response_state["final_answer"]
    contexts = [_unwrap_context(document) for document in retrieval_state["documents"]]
    return answer, contexts, latency_seconds


def _score_with_ragas(
    question: str, answer: str, contexts: list[str], reference: str
) -> dict[str, float]:
    """Score LLM-only Ragas metrics with Ragas' current Gemini adapter."""
    try:
        from google import genai
        from ragas.llms import llm_factory
        from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness
    except ImportError as error:
        raise RuntimeError(
            "Ragas is not installed. Install dependencies with "
            "`uv pip install --python .venv/bin/python -r requirements.txt`."
        ) from error

    # Ragas 0.4 collection metrics require its modern Instructor-backed adapter,
    # rather than the legacy LangChain wrapper. The evaluation path stays
    # isolated from request routing, but tries the same configured Gemini keys
    # in order when a temporary provider error occurs. These metrics are
    # LLM-only, so the embedding pipeline is not touched.
    from app.config import settings
    from app.services.llm.provider_router import GEMINI_CHAT_MODEL

    api_keys = [settings.GEMINI_API_KEY.get_secret_value()]
    if settings.GEMINI_API_KEY_2 is not None:
        secondary_key = settings.GEMINI_API_KEY_2.get_secret_value().strip()
        if secondary_key:
            api_keys.append(secondary_key)
    evaluator_llms = [
        llm_factory(
            GEMINI_CHAT_MODEL,
            provider="google",
            client=genai.Client(api_key=api_key),
            temperature=0,
        )
        for api_key in api_keys
    ]
    faithfulness_arguments = {
        "user_input": question,
        "response": answer,
        "retrieved_contexts": contexts,
    }
    reference_arguments = {
        "user_input": question,
        "reference": reference,
        "retrieved_contexts": contexts,
    }
    metric_calls = {
        "faithfulness": (Faithfulness, faithfulness_arguments),
        "context_precision": (ContextPrecision, reference_arguments),
        "context_recall": (ContextRecall, reference_arguments),
    }
    scores: dict[str, float] = {}
    for name, (metric_class, arguments) in metric_calls.items():
        last_error: Exception | None = None
        for attempt in range(RAGAS_MAX_RETRIES):
            for evaluator_llm in evaluator_llms:
                try:
                    score = metric_class(llm=evaluator_llm).score(**arguments)
                    scores[name] = round(float(score.value), 4)
                    break
                except Exception as error:  # pragma: no cover - provider dependent
                    last_error = error
            if name in scores:
                break
            if attempt < RAGAS_MAX_RETRIES - 1:
                time.sleep(2**attempt)
        if name not in scores:
            raise RuntimeError(
                f"Ragas {name} could not obtain a Gemini verdict after "
                f"{RAGAS_MAX_RETRIES} attempts."
            ) from last_error
    return scores


def _summarize(records: list[dict[str, Any]], include_ragas: bool) -> dict[str, Any]:
    vector_metrics = [record["vector_retrieval"] for record in records]
    rag_metrics = [record["ragas"] for record in records if record.get("ragas")]
    summary: dict[str, Any] = {
        "vector_retrieval_at_5": {
            "hit_rate_at_5": _mean([metric["hit_at_5"] for metric in vector_metrics]),
            "mrr_at_5": _mean([metric["mrr_at_5"] for metric in vector_metrics]),
            "mean_latency_seconds": _mean(
                [metric["latency_seconds"] for metric in vector_metrics]
            ),
            "p95_latency_seconds": _percentile(
                [metric["latency_seconds"] for metric in vector_metrics], 0.95
            ),
        },
        "end_to_end": {
            "mean_latency_seconds": _mean(
                [record["end_to_end_latency_seconds"] for record in records]
            ),
            "p95_latency_seconds": _percentile(
                [record["end_to_end_latency_seconds"] for record in records], 0.95
            ),
        },
    }
    if include_ragas and rag_metrics:
        summary["ragas"] = {
            metric: _mean([score[metric] for score in rag_metrics])
            for metric in ("faithfulness", "context_precision", "context_recall")
        }
    return summary


def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    skip_ragas: bool = False,
    max_samples: int | None = None,
) -> dict[str, Any]:
    dataset = _load_dataset(dataset_path)
    records: list[dict[str, Any]] = []

    samples = dataset["samples"][:max_samples] if max_samples else dataset["samples"]
    for sample in samples:
        question = sample["question"]
        vector_metrics, retrieved_sources = _source_retrieval_metrics(
            question, set(sample["expected_sources"])
        )
        answer, contexts, latency_seconds = _run_production_rag(question)
        ragas_scores = (
            None
            if skip_ragas
            else _score_with_ragas(
                question=question,
                answer=answer,
                contexts=contexts,
                reference=sample["reference"],
            )
        )
        records.append(
            {
                "id": sample["id"],
                "category": sample["category"],
                "question": question,
                "expected_sources": sample["expected_sources"],
                "vector_retrieval": {
                    **vector_metrics,
                    "retrieved_sources": retrieved_sources,
                },
                "answer": answer,
                "retrieved_context_count": len(contexts),
                "end_to_end_latency_seconds": round(latency_seconds, 4),
                "ragas": ragas_scores,
            }
        )
        print(
            f"Completed {sample['id']}: "
            f"Hit@5={vector_metrics['hit_at_5']:.0f}, "
            f"latency={latency_seconds:.2f}s"
        )

    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset["name"],
        "sample_count": len(records),
        "ragas_enabled": not skip_ragas,
        "summary": _summarize(records, include_ragas=not skip_ragas),
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the production ContextHub RAG path."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Run only deterministic retrieval and latency measurements.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="Evaluate only the first N benchmark samples (useful for smoke tests).",
    )
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        skip_ragas=args.skip_ragas,
        max_samples=args.max_samples,
    )
    print("\nEvaluation summary:")
    print(json.dumps(report["summary"], indent=2))
    print(f"\nSaved full report to {args.output}")


if __name__ == "__main__":
    main()
