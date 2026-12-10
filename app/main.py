from app.logging_config import configure_logfire, configure_logging

configure_logging()

import logging
from typing import Optional

import logfire
from dotenv import load_dotenv
from fastapi import FastAPI, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agents.graph import rag_agent
from app.agents.nodes.planner import get_direct_conversation_response
from app.agents.state import AgentState
from app.guardrails import InputGuardManager
from app.guardrails.colang.responses import format_blocked_response
from app.guardrails.limits import HARD_MAX_QUERY_LENGTH

logger = logging.getLogger(__name__)

load_dotenv()

configure_logfire()

app = FastAPI(title="Enterprise Agentic RAG API")

input_guard_manager = InputGuardManager()


class QueryRequest(BaseModel):
    q: str = Field(min_length=1, max_length=HARD_MAX_QUERY_LENGTH)
    thread_id: Optional[str] = Field(default="default_user", max_length=128)


def _blocked_query_payload(
    question: str,
    reason: str,
    *,
    answer: str | None = None,
    **response_kwargs,
) -> dict:
    return {
        "question": question,
        "answer": answer or format_blocked_response(reason, **response_kwargs),
        "thought_process": [f"Request blocked by {reason}."],
        "status": "blocked",
        "sources": [],
    }


@app.exception_handler(RequestValidationError)
async def query_validation_exception_handler(
    request,
    exc: RequestValidationError,
):
    if request.url.path != "/query":
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    for error in exc.errors():
        if error.get("loc") != ("body", "q"):
            continue

        error_type = error.get("type")

        if error_type == "string_too_long":
            return JSONResponse(
                content=_blocked_query_payload("", "REQUEST_TOO_LONG"),
            )

        if error_type in {"string_too_short", "missing"}:
            return JSONResponse(
                content=_blocked_query_payload("", "INVALID_INPUT"),
            )

    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/")
def home():
    return {
        "message": "Enterprise LangGraph RAG API is live."
    }


@app.get("/graph")
def get_graph_image():
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(
            content=png_bytes,
            media_type="image/png",
        )
    except Exception as e:
        return {
            "error": f"Could not generate graph image: {e}"
        }


@app.post("/query")
async def query(request: QueryRequest):
    thread_id = request.thread_id or "default_user"

    direct_response = get_direct_conversation_response(request.q)
    if direct_response:
        return {
            "question": request.q,
            "answer": direct_response,
            "thought_process": [
                "Intent: Conversational",
                "Retrieval: Skipped",
                "LLM: Skipped",
            ],
            "status": "Response generated.",
            "sources": [],
        }

    try:
        with logfire.span("Input Guardrails"):

            guard_result = await input_guard_manager.evaluate(request.q)

            if guard_result.blocked:
                reason = guard_result.reason or "UNKNOWN"

                logfire.info(
                    f"Request blocked by guardrail: {reason}"
                )

                return _blocked_query_payload(
                    request.q,
                    reason,
                    answer=guard_result.response,
                )

        initial_state: AgentState = {
            "messages": [
                {
                    "role": "user",
                    "content": request.q,
                }
            ],
            "current_query": request.q,
            "documents": [],
            "plan": ["Start"],
            "status": "Initializing Graph...",
            "final_answer": "",
        }

        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
            }
        }

        with logfire.span("LangGraph Execution"):

            final_output = await rag_agent.ainvoke(
                initial_state,
                config=config,
            )

        return {
            "question": request.q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
        }

    except Exception:
        logfire.exception("Backend execution failed.")
        logger.exception("Backend execution failed.")

        return {
            "question": request.q,
            "answer": (
                "I apologize, but I encountered an internal error "
                "while processing your request."
            ),
            "thought_process": [
                "Error encountered during execution."
            ],
            "status": "error",
            "sources": [],
        }
