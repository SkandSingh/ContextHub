import logfire
from app.agents.state import AgentState
from app.services.retrieval.pinecone_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents
from app.guardrails.retrieval import RetrievedDocumentGuard

document_guard = RetrievedDocumentGuard()

def retrieve_node(state: AgentState):
    """
    Performs vector search and semantic reranking for technical queries.
    """
    query = state["current_query"]

    with logfire.span("Knowledge Retrieval"):
        logfire.info(f"Searching Pinecone for: {query}")
        raw_results = search_enterprise_knowledge(query, limit=15)
        logfire.info(f"Retrieved {len(raw_results)} candidates from vector database")

        doc_contents = [doc['content'] for doc in raw_results]

        with logfire.span("Semantic Reranking"):
            reranked_contents = rerank_documents(query, doc_contents, top_n=5)
            logfire.info("Reranking complete. Kept top 5 most relevant chunks.")

        safe_contents = document_guard.filter(reranked_contents)
        formatted_docs = [
            f"<retrieved_document index=\"{index}\">\n{document}\n</retrieved_document>"
            for index, document in enumerate(safe_contents, start=1)
        ]

    return {
        "documents": formatted_docs,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"]
    }
