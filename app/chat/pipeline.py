import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from langsmith import traceable
from app.chat.embeddings import embed_chunks
from app.chat.generator import generate_answer
from app.chat.ingestion import ingest_file
from app.chat.tools import search_web
from app.chat.vector_store import get_index_stats, get_pinecone_index, store_chunks

from config import Settings

settings = Settings()



GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set")


CACHE_PATH = Path(__file__).resolve().parent.parent / ".indexed_documents.json"
MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# Document indexing cache
# ---------------------------------------------------------------------------

def _load_index_cache() -> Dict[str, Any]:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_index_cache(cache: Dict[str, Any]) -> None:
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def compute_file_hash(file_path: str) -> str:
    hash_obj = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_obj.update(chunk)
    return hash_obj.hexdigest()


def _get_cached_documents(index_name: str) -> Dict[str, Any]:
    cache = _load_index_cache()
    return cache.get(index_name, {})


def is_document_indexed(index_name: str, doc_hash: str) -> bool:
    return doc_hash in _get_cached_documents(index_name)


def mark_document_indexed(index_name: str, doc_hash: str, metadata: Dict[str, Any]) -> None:
    cache = _load_index_cache()
    index_cache = cache.setdefault(index_name, {})
    index_cache[doc_hash] = metadata
    _save_index_cache(cache)


def ingest_and_index_document(
    file_path: str,
    source_name: str,
    index_name: str,
    batch_size: int = 96,
) -> Dict[str, Any]:
    """Ingest a document, chunk it, embed it, and upsert it into Pinecone."""
    doc_hash = compute_file_hash(file_path)
    if is_document_indexed(index_name, doc_hash):
        cached = _get_cached_documents(index_name)[doc_hash]
        return {
            "index_name": index_name,
            "chunk_count": cached.get("chunk_count", 0),
            "stored_chunk_ids": cached.get("stored_chunk_ids", []),
            "status": "already_indexed",
            "doc_hash": doc_hash,
        }

    chunks = ingest_file(file_path, source_name=source_name)
    result = store_chunks(chunks, index_name=index_name, batch_size=batch_size)

    payload = {
        "index_name": index_name,
        "chunk_count": len(chunks),
        "stored_chunk_ids": result["stored_chunk_ids"],
        "status": "indexed",
        "doc_hash": doc_hash,
    }
    mark_document_indexed(index_name, doc_hash, payload)
    return payload


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve_relevant_chunks(index_name: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Embed a query, retrieve the most relevant chunks from Pinecone, and return them."""
    if not query.strip():
        raise ValueError("query must not be empty")

    index = get_pinecone_index(index_name)
    embeddings = embed_chunks([{"text": query}])

    if not embeddings:
        return []

    response = index.query(vector=embeddings[0], top_k=top_k, include_metadata=True)
    matches = _extract_matches(response)

    retrieved_chunks: List[Dict[str, Any]] = []
    for match in matches:
        if isinstance(match, dict):
            match_id = match.get("id")
            score = match.get("score")
            metadata = match.get("metadata", {}) or {}
        else:
            match_id = getattr(match, "id", None)
            score = getattr(match, "score", None)
            metadata = getattr(match, "metadata", {}) or {}

        if isinstance(metadata, dict):
            text = metadata.get("text", "")
            source = metadata.get("source", "")
        else:
            text = ""
            source = ""

        retrieved_chunks.append(
            {
                "id": match_id,
                "score": score,
                "text": text,
                "source": source,
            }
        )

    return retrieved_chunks


def _extract_matches(response: Any) -> List[Any]:
    """Normalize Pinecone query responses to a list of match objects."""
    if isinstance(response, dict):
        return response.get("matches", [])

    if hasattr(response, "to_dict"):
        payload = response.to_dict()
        if isinstance(payload, dict):
            return payload.get("matches", [])

    return getattr(response, "matches", [])


def _format_chat_history(chat_history: List[Dict[str, Any]] | None) -> str:
    if not chat_history:
        return "No prior conversation."

    lines = []
    for turn in chat_history:
        role = "User" if turn.get("role") == "user" else "Assistant"
        text = str(turn.get("text", "")).strip()
        if text:
            lines.append(f"{role}: {text}")

    return "\n".join(lines) if lines else "No prior conversation."



def get_index_summary(index_name: str) -> Dict[str, Any]:
    try:
        stats = get_index_stats(index_name)
        return {
            "exists": True,
            "vector_count": stats.get("total_vector_count", 0),
            "dimension": stats.get("dimension", 0),
            "stats": stats,
        }
    except Exception as e:
        return {"exists": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Agentic pipeline (LangGraph)
# ---------------------------------------------------------------------------

def _call_llm(system_prompt: str, user_prompt: str, model: str = settings.llm_model) -> str:
    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name=model)
    for attempt in range(3):
        try:
            response = llm.invoke(
                [("system", system_prompt), ("human", user_prompt)]
            )
            return response.content.strip()
        except Exception:
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("LLM call failed after retries")


class AgentState(TypedDict):
    query: str               # current query (may get rewritten by transform_query)
    original_query: str      # the user's actual question, for final generation/grading
    index_name: str
    top_k: int
    chat_history: Optional[List[Dict[str, Any]]]
    documents: List[Dict[str, Any]]
    used_web_search: bool
    generation: str
    grade_retries: int
    generation_retries: int


def router_question(state: AgentState) -> str:
    """Route the question to either 'vectorstore', 'web_search', or 'direct'."""
    response = _call_llm(
        system_prompt=settings.route_question_prompt,
        user_prompt=state["query"])
    if "web_search" in response or "web search" in response:
        return "web_search"
    if "direct" in response:
        return "direct"
    return "vectorstore"


def retrieve(state: AgentState) -> AgentState:
    """Retrieve documents from vector store or web search based on routing."""
    docs = retrieve_relevant_chunks(
        index_name=state["index_name"], query=state["query"], top_k=state["top_k"]
        )
    return {**state, "documents": docs}


def grade_documents(state: AgentState) -> AgentState:
    """Grade retrieved documents for relevance to the original query."""
    relevant_docs = []
    for doc in state["documents"]:
        grade = _call_llm(
            system_prompt="you are a helpful assistant. Grade whether a passage is relevant to a question. Respond with only 'yes' or 'no'.",
            user_prompt=f"Question: {state['original_query']}\n\nDocument: {doc['text']}"
        )
        if "yes" in grade.lower():
            relevant_docs.append(doc)
    return {**state, "documents": relevant_docs}


def decide_to_generate(state: AgentState) -> str:
    if state["documents"]:
        return "generate"
    if state["grade_retries"] >= MAX_RETRIES:
        # the document doesn't seem to have this - fall back to the web
        # instead of forcing a generation with no context at all
        return "web_search"
    return "transform_query"


def transform_query(state: AgentState) -> AgentState:
    system = (
        "Rewrite the user's question to be more effective for vector search "
        "retrieval against a document index. Return only the rewritten question."
    )
    rewritten = _call_llm(system, state["query"])
    return {**state, "query": rewritten, "grade_retries": state["grade_retries"] + 1}


def web_search_node(state: AgentState) -> AgentState:
    try:
        results = search_web(state["original_query"], max_results=3)
    except Exception:
        # web search failing shouldn't crash the whole pipeline — fall
        # through to generate(), which handles empty documents gracefully
        results = []
    return {**state, "documents": results, "used_web_search": True}


def generate(state: AgentState) -> AgentState:
    answer = generate_answer(
        query=state["original_query"],
        context_chunks=state["documents"],
        conversation_history=state.get("chat_history"),
    )
    if state.get("used_web_search") and state["documents"]:
        answer += "\n\n_This answer was generated using web search results, not your uploaded document._"
    return {
        **state,
        "generation": answer,
        "generation_retries": state["generation_retries"] + 1,
    }


def direct_answer(state: AgentState) -> AgentState:
    history_text = _format_chat_history(state.get("chat_history"))

    system = "You are a helpful assistant. Use the conversation history for context if relevant."
    user = f"Conversation so far:\n{history_text}\n\nUser: {state['query']}"
    answer = _call_llm(system, user)
    return {**state, "generation": answer}


def grade_generation(state: AgentState) -> str:
    if not state["documents"]:
        return "useful"  # nothing to check against — accept as-is

    if state["generation_retries"] >= MAX_RETRIES:
        return "useful"  # stop looping, accept whatever we have

    if state.get("used_web_search"):
        # web results are trusted as-is, matching the original diagram
        # (web_search -> generate -> END, no retry loop on web-sourced answers)
        return "useful"

    context = "\n\n".join(d.get("text", "") for d in state["documents"])
    system = (
        "Check whether an answer is grounded in the given context (not "
        "hallucinated) and actually addresses the question. Respond with "
        "exactly one of: 'supported', 'not_supported', 'not_useful'."
    )
    user = (
        f"Context:\n{context}\n\nQuestion: {state['original_query']}\n\n"
        f"Answer:\n{state['generation']}"
    )
    verdict = _call_llm(system, user).lower()

    if "not_supported" in verdict:
        return "not supported"
    if "not_useful" in verdict:
        return "not useful"
    return "useful"


def build_agentic_pipeline() -> StateGraph:
    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate)
    workflow.add_node("direct_answer", direct_answer)

    workflow.set_conditional_entry_point(
        router_question,
        {"vectorstore": "retrieve", "web_search": "web_search", "direct": "direct_answer"},
    )

    workflow.add_edge("direct_answer", END)
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
            "web_search": "web_search",
        },
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_conditional_edges(
        "generate",
        grade_generation,
        {"not supported": "generate", "useful": END, "not useful": "transform_query"},
    )

    return workflow.compile()


_graph = None


def get_agentic_graph():
    global _graph
    if _graph is None:
        _graph = build_agentic_pipeline()
    return _graph


def answer_query_agentic(
    index_name: str,
    query: str,
    top_k: int = 5,
    chat_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    graph = get_agentic_graph()
    initial_state: AgentState = {
        "query": query,
        "original_query": query,
        "index_name": index_name,
        "top_k": top_k,
        "chat_history": chat_history,
        "documents": [],
        "used_web_search": False,
        "generation": "",
        "grade_retries": 0,
        "generation_retries": 0,
    }
    final_state = graph.invoke(initial_state)
    return {
        "answer": final_state.get("generation", ""),
        "retrieved_chunks": final_state.get("documents", []),
        "used_web_search": final_state.get("used_web_search", False),
    }


def answer_query(
    index_name: str,
    query: str,
    top_k: int = 5,
    chat_history: List[Dict[str, Any]] | None = None,
    file_path: str | None = None,
    source_name: str | None = None,
    batch_size: int = 96,
) -> Dict[str, Any]:
    """Answer a question, optionally ingesting a new file first.

    - Pass file_path (and source_name) when there's a new document to
      index before answering — it's ingested first, then folded into
      the same agentic flow below.
    - Omit file_path when the document is already indexed — this just
      runs the agentic graph directly.

    Either way, every answer routes through the agentic graph: chit-chat
    skips retrieval, questions the document can't answer fall back to
    web search, retrieved chunks are graded and the query rewritten on
    bad retrieval, and the final answer's groundedness is checked before
    it's returned.
    """
    indexing_result = None
    if file_path is not None:
        indexing_result = ingest_and_index_document(
            file_path=file_path,
            source_name=source_name or file_path,
            index_name=index_name,
            batch_size=batch_size,
        )

    result = answer_query_agentic(
        index_name=index_name, query=query, top_k=top_k, chat_history=chat_history
    )

    if indexing_result is not None:
        result = {**result, "indexing": indexing_result}

    return result