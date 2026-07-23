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
MAX_RETRIES = 2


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
# Retrieval & Formatting
# ---------------------------------------------------------------------------

def retrieve_relevant_chunks(index_name: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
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

        metadata = metadata or {}
        retrieved_chunks.append(
            {
                "id": match_id,
                "score": score,
                "text": metadata.get("text", ""),
                "source": metadata.get("source", ""),
            }
        )

    return retrieved_chunks


def _extract_matches(response: Any) -> List[Any]:
    if isinstance(response, dict):
        return response.get("matches", [])
    if hasattr(response, "to_dict"):
        payload = response.to_dict()
        if isinstance(payload, dict):
            return payload.get("matches", [])
    return getattr(response, "matches", [])


def _format_chat_history(chat_history: Optional[List[Dict[str, Any]]]) -> str:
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
# Agentic Pipeline (LangGraph)
# ---------------------------------------------------------------------------

def _call_llm(system_prompt: str, user_prompt: str, model: str = settings.llm_model) -> str:
    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name=model)
    for attempt in range(3):
        try:
            response = llm.invoke([("system", system_prompt), ("human", user_prompt)])
            return response.content.strip()
        except Exception:
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("LLM call failed after retries")


class AgentState(TypedDict):
    query: str
    original_query: str
    index_name: str
    top_k: int
    chat_history: Optional[List[Dict[str, Any]]]
    documents: List[Dict[str, Any]]
    used_web_search: bool
    generation: str
    grade_retries: int
    generation_retries: int
    fallback_reason: Optional[str]


# SHort term Memory

# Query contextualization (history-aware query rewriting)


CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given a chat history and the latest user question which might reference "
    "context in the chat history, rewrite it into a standalone question that "
    "can be understood without the chat history. Do NOT answer the question, "
    "just reformulate it if needed, otherwise return it exactly as given."
)


def contextualize_query_node(state: AgentState) -> AgentState:
    """Rewrite a follow-up question into a standalone query using chat history.

    Runs first in the graph, before routing/retrieval, since everything
    downstream (routing, vector search) depends on the query making sense
    on its own — without this, follow-ups like "what about X?" retrieve
    poorly because they have no anchor to the prior topic.
    """
    history = state.get("chat_history")
    if not history:
        # first turn — nothing to contextualize against
        return state

    history_text = _format_chat_history(history)
    user_prompt = f"Chat history:\n{history_text}\n\nLatest question: {state['query']}"

    rewritten = _call_llm(
        system_prompt=CONTEXTUALIZE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )

    return {**state, "query": rewritten, "original_query": rewritten}

def classify_query_route(query: str) -> str:
    normalized = (query or "").strip().lower()
    if not normalized:
        return "vectorstore"

    web_keywords = [
        "latest", "news", "today", "current", "weather", "stock",
        "price", "game", "release", "version", "trend", "who won",
        "search the web", "web search"
    ]
    document_keywords = [
        "database", "db", "schema", "table", "column", "row", "sql",
        "query", "record", "uploaded", "document", "file", "pdf",
        "context", "index", "repository", "dataset", "data model",
        "relation", "join", "primary key", "foreign key"
    ]

    if any(keyword in normalized for keyword in web_keywords):
        return "web_search"
    if any(keyword in normalized for keyword in document_keywords):
        return "vectorstore"
    return "vectorstore"


def router_question(state: AgentState) -> str:
    route = classify_query_route(state["query"])
    if route in {"vectorstore", "web_search"}:
        return route

    response = _call_llm(
        system_prompt=settings.route_question_prompt,
        user_prompt=state["query"]
    )
    if "web_search" in response.lower():
        return "web_search"
    return "vectorstore"


def retrieve(state: AgentState) -> AgentState:
    docs = retrieve_relevant_chunks(
        index_name=state["index_name"], query=state["query"], top_k=state["top_k"]
    )
    return {**state, "documents": docs}


def grade_documents(state: AgentState) -> AgentState:
    """Batch-grade retrieved documents to reduce network turnarounds."""
    if not state["documents"]:
        return state
    doc_snippets = "\n\n".join(
        [f"Document [{i}]: {doc['text']}" for i, doc in enumerate(state["documents"])]
    )
    system = (
        "You are an evaluator. Given a question and a list of numbered documents, "
        "identify which documents contain relevant information to answer the question. "
        "Return ONLY a comma-separated list of relevant document indices (e.g., '0, 2'). "
        "If none are relevant, return 'none'."
    )
    user = f"Question: {state['original_query']}\n\nDocuments:\n{doc_snippets}"
    verdict = _call_llm(system_prompt=system, user_prompt=user).lower()
    if "none" in verdict or not verdict.strip():
        return {**state, "documents": []}
    # Extract clean integer indices safely using set parsing
    relevant_indices = {
        int(token)
        for token in verdict.replace(",", " ").split()
        if token.isdigit()
    }
    relevant_docs = [
        doc for idx, doc in enumerate(state["documents"])
        if idx in relevant_indices
    ]
    return {**state, "documents": relevant_docs}


def decide_to_generate(state: AgentState) -> str:
    if state["documents"]:
        return "generate"
    if state["grade_retries"] >= MAX_RETRIES:
        state["fallback_reason"] = "max_retries_exceeded" 
        return "web_search"
    return "transform_query"

def transform_query(state: AgentState) -> AgentState:
    """Rewrite the query to be more effective for vector search retrieval."""
    system = (
        "Rewrite the user's question to be more effective for vector search "
        "retrieval against a document index. Return only the rewritten question."
    )
    rewritten = _call_llm(system, state["query"])
    return {**state, "query": rewritten, "grade_retries": state["grade_retries"] + 1}


def _invoke_search_web(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    if hasattr(search_web, "invoke"):
        return search_web.invoke({"query": query, "max_results": max_results})
    return search_web(query, max_results=max_results)


def web_search_node(state: AgentState) -> AgentState:
    try:
        results = _invoke_search_web(state["original_query"], max_results=3)
    except Exception:
        results = []
    return {**state, "documents": results, "used_web_search": True}


def generate(state: AgentState) -> AgentState:
    answer = generate_answer(
        query=state["original_query"],
        context_chunks=state["documents"],
        conversation_history=state.get("chat_history"),
    )
    
    if state.get("used_web_search") and state["documents"]:
        if state.get("fallback_reason") == "max_retries_exceeded":
            answer += (
                "\n\n> ⚠️ **Note:** No relevant context was found in your uploaded document/database "
                f"after {MAX_RETRIES} retrieval attempts. This answer was generated using web search instead."
            )
        else:
            answer += "\n\n_This answer was generated using web search results, not your uploaded document._"

    return {
        **state,
        "generation": answer,
        "generation_retries": state["generation_retries"] + 1,
    }

def grade_generation(state: AgentState) -> str:
    """Grade the generated answer to determine if it is useful or not."""
    if not state["documents"] or state.get("used_web_search"):
        return "useful"

    if state["generation_retries"] >= MAX_RETRIES:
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

    if "not_supported" in verdict or "not_useful" in verdict:
        return "not_useful"
    return "useful"

def build_agentic_pipeline() -> StateGraph:
    workflow = StateGraph(AgentState)
    workflow.add_node("contextualize_query", contextualize_query_node)  # NEW
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate)

    workflow.set_entry_point("contextualize_query")                     # CHANGED
    workflow.add_conditional_edges(                                     # CHANGED
        "contextualize_query",
        router_question,
        {"vectorstore": "retrieve", "web_search": "web_search"},
    )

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
        {"useful": END, "not_useful": "transform_query"},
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
    chat_history: Optional[List[Dict[str, Any]]] = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    batch_size: int = 96,
) -> Dict[str, Any]:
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