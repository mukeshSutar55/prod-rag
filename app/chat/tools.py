from typing import Any, Dict, List

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None


def search_web(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """Search the web and return results shaped like retrieved chunks
    (text/source/score), so downstream grading/generation code can treat
    web results the same way as Pinecone matches.
    """
    if DDGS is None:
        raise RuntimeError(
            "Optional dependency 'duckduckgo-search' is not installed. "
            "Install with: pip install duckduckgo-search"
        )

    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        raise RuntimeError(f"Web search failed: {e}") from e

    results: List[Dict[str, Any]] = []
    for r in raw_results:
        title = r.get("title", "")
        snippet = r.get("body", "")
        url = r.get("href", "")
        text = f"{title}\n{snippet}".strip()

        if not text:
            continue

        results.append(
            {
                "id": url or title,
                "text": text,
                "source": url or "web",
                "score": None,
            }
        )

    return results