# ContextHub RAG evaluation

`ai_ml_benchmark.json` is a manually curated, source-labelled benchmark for
the AI/ML corpus currently in Pinecone. It measures the production retrieval
and answer flow; it does not use synthetic claims or a separate demo pipeline.

Run the full evaluation after the configured Pinecone index and Gemini keys are
available:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m evaluation.run_rag_eval
```

The resulting `evaluation/results/latest.json` contains the raw answers,
retrieved source labels, per-question latency, and aggregate statistics.

Metrics:

- **Hit Rate@5** — share of questions whose expected source appears in the top
  five vector-search results.
- **MRR@5** — rewards returning the expected source earlier in those five
  results.
- **Mean and p95 latency** — vector-search and end-to-end response time.
- **Ragas Faithfulness** — whether answer claims are supported by the retrieved
  context.
- **Ragas Context Precision** — whether relevant context is ranked early.
- **Ragas Context Recall** — how much of the benchmark reference answer is
  supported by the retrieved context.

The three Ragas metrics are LLM-only metrics. Ragas uses its current official
Gemini adapter with ContextHub's configured primary Gemini key; it is isolated
from request routing because Ragas 0.4's collection metrics require that
adapter. It uses the application's configured Gemini chat model and tries the
secondary configured Gemini key if a temporary evaluator request fails. No
embedding is sent through Ragas and the production Gemini embedding pipeline
remains unchanged.

`--skip-ragas` runs the deterministic retrieval and latency portion only. It is
useful for inexpensive smoke tests; it is not a substitute for the full Ragas
evaluation.

Use `--max-samples 1` to validate a full Ragas run before evaluating the whole
benchmark.

Treat the generated figures as a dated benchmark of this exact dataset, index,
and model configuration. Re-run the command after changing corpus content,
embedding model, retrieval, ranking, prompts, or provider model before using
the values in a portfolio or resume.
