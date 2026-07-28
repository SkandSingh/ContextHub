import os
from typing import Optional

import logfire
from dotenv import load_dotenv
from fastapi import FastAPI, Response
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from app.agents.graph import rag_agent
from app.agents.state import AgentState

load_dotenv()

logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

app = FastAPI(title="Enterprise Agentic RAG API")


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph")
def get_graph_image():
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


@app.post("/query")
def query(request: QueryRequest):
    thread_id = request.thread_id or "default_user"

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

    try:
        final_output = rag_agent.invoke(initial_state, config=config)

        return {
            "question": request.q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
        }

    except Exception as e:
        logfire.error(f"Backend Execution Failed: {e}")

        return {
            "question": request.q,
            "answer": "I apologize, but I encountered an internal error while processing your request.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": [],
        }