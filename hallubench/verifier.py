from typing import Dict, List, Tuple
import re
import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\w+")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    # naive split; keep punctuation
    sents = re.split(_SENT_SPLIT, text)
    return [s.strip() for s in sents if s.strip()]


def _tokens(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


def _numbers(text: str) -> List[str]:
    return _NUMBER_RE.findall(text)


def support_score(claim: str, evidence: str) -> float:
    """Heuristic support score in [0,1] based on token and number overlap."""
    ctoks = set(_tokens(claim))
    etoks = set(_tokens(evidence))
    if not ctoks:
        return 1.0
    inter = len(ctoks & etoks)
    base = inter / max(1, len(ctoks))
    # number consistency bonus/penalty
    cnums = set(_numbers(claim))
    if cnums:
        base *= 1.0 if cnums & set(_numbers(evidence)) else 0.5
    return float(min(1.0, max(0.0, base)))


def highlight_unsupported(answer: str, evidence: str, threshold: float = 0.2) -> Tuple[str, float]:
    """Return HTML with unsupported tokens highlighted and token-level faithfulness."""
    atoks = _tokens(answer)
    etoks = set(_tokens(evidence))
    if not atoks:
        return "", 1.0
    supported_mask = [1 if t in etoks else 0 for t in atoks]
    faith = float(sum(supported_mask) / len(supported_mask))

    # reconstruct with original spacing while highlighting unsupported tokens
    out = []
    idx = 0
    for m in _WORD_RE.finditer(answer):
        token = m.group(0)
        low = token.lower()
        span = token
        if idx < len(supported_mask) and supported_mask[idx] == 0:
            span = f"<mark style='background-color:#ffd6d6'>{token}</mark>"
        out.append((m.start(), m.end(), span))
        idx += 1

    html = []
    last = 0
    for s, e, span in out:
        html.append(answer[last:s])
        html.append(span)
        last = e
    html.append(answer[last:])
    return "".join(html), faith


def verify_answer_against_context(answer: str, context: str) -> Dict:
    """
    Verify each sentence in the answer against the context.
    Returns dict with per-sentence support and overall faithfulness.
    """
    sents = _sentences(answer)
    if not sents:
        return {
            "sentence_support": [],
            "faithfulness": 1.0,
            "binary": True,
            "highlight_html": "",
        }

    # For simplicity, treat entire context as evidence
    evidence = context
    scores = [support_score(s, evidence) for s in sents]
    overall = float(np.mean(scores)) if scores else 1.0
    highlight_html, token_faith = highlight_unsupported(answer, evidence)
    # Combine sentence- and token-level signals
    faithfulness = float(0.6 * overall + 0.4 * token_faith)
    return {
        "sentence_support": scores,
        "faithfulness": faithfulness,
        "binary": bool(faithfulness >= 0.7),
        "highlight_html": highlight_html,
    }
