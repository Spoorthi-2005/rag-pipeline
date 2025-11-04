from typing import List, Tuple
import requests

WIKI_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"


def wikipedia_retrieve(query: str, top_k: int = 2, timeout: float = 6.0) -> List[Tuple[str, str]]:
    """
    Return a list of (title, summary_text) tuples from Wikipedia.
    Uses opensearch to find titles, then fetches REST summaries.
    """
    try:
        params = {
            "action": "opensearch",
            "search": query,
            "limit": str(top_k),
            "namespace": 0,
            "format": "json",
        }
        r = requests.get(WIKI_SEARCH_URL, params=params, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        titles = data[1] if isinstance(data, list) and len(data) >= 2 else []
        out: List[Tuple[str, str]] = []
        for t in titles:
            if not t:
                continue
            sr = requests.get(WIKI_SUMMARY_URL.format(requests.utils.quote(t)), timeout=timeout)
            if sr.status_code != 200:
                continue
            js = sr.json()
            # prefer extract or description
            text = js.get("extract") or js.get("description") or ""
            if text:
                out.append((t, text))
        return out
    except Exception:
        return []
