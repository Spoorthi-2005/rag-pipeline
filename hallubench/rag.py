from typing import Tuple
import re

_WORD_RE = re.compile(r"\w+")


def _sentences(text: str):
    return re.split(r"(?<=[.!?])\s+", text.strip()) if text.strip() else []


def _keywords(text: str):
    toks = [t.lower() for t in _WORD_RE.findall(text)]
    return set([t for t in toks if len(t) > 2])


def baseline_generate(query: str, context: str) -> str:
    """
    Very simple baseline: return a short summary-like sentence using most frequent tokens in context.
    """
    if not context.strip():
        return "I don't know."
    sents = _sentences(context)
    if sents:
        return sents[0]
    return context[:256]


def improved_generate(query: str, context: str) -> str:
    """
    Heuristic improved generator: select sentence from context with highest keyword overlap with the query.
    If none, fall back to baseline.
    """
    if not context.strip():
        return "I don't know."
    qk = _keywords(query)
    sents = _sentences(context)
    if not sents:
        return baseline_generate(query, context)
    scored = []
    for s in sents:
        sk = _keywords(s)
        overlap = len(qk & sk)
        scored.append((overlap, s))
    scored.sort(reverse=True)
    best = scored[0][1] if scored else sents[0]
    return best
