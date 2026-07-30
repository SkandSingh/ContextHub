import os
from typing import Optional

import logfire
from dotenv import load_dotenv
from fastapi import FastAPI, Response
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agents.graph import rag_agent
from app.agents.state import AgentState
from app.guardrails import InputGuardManager

load_dotenv()

logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

app = FastAPI(title="Enterprise Agentic RAG API")

input_guard_manager = InputGuardManager()


class QueryRequest(BaseModel):
    q: str = Field(min_length=1, max_length=5000)
    thread_id: Optional[str] = Field(default="default_user", max_length=128)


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

    try:
        with logfire.span("Input Guardrails"):

            guard_result = await input_guard_manager.evaluate(request.q)

            if guard_result.blocked:
                logfire.info(
                    f"Request blocked by guardrail: {guard_result.reason}"
                )

                return {
                    "question": request.q,
                    "answer": guard_result.response,
                    "thought_process": [
                        f"Request blocked by {guard_result.reason}."
                    ],
                    "status": "blocked",
                    "sources": [],
                }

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
