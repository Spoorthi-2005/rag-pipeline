from typing import List, Dict
import random
import re

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


ENT_SWAP = {
    # simple deterministic swaps for demo
    "alexander graham bell": "elisha gray",
    "canberra": "sydney",
    "alexander fleming": "louis pasteur",
    "leonardo da vinci": "michelangelo",
    "jupiter": "saturn",
    "agra": "delhi",
    "jane austen": "charlotte brontë",
}


def _swap_entities(text: str) -> str:
    low = text.lower()
    for k, v in ENT_SWAP.items():
        if k in low:
            # preserve original casing by replacing on lowercase map
            start = low.index(k)
            end = start + len(k)
            return text[:start] + v + text[end:]
    return text


def _perturb_number(text: str) -> str:
    nums = list(_NUMBER_RE.finditer(text))
    if not nums:
        return text
    m = random.choice(nums)
    val = m.group(0)
    try:
        if "." in val:
            new = str(round(float(val) + 1.0, 2))
        else:
            new = str(int(val) + 1)
    except Exception:
        new = val
    return text[:m.start()] + new + text[m.end():]


def make_adversarial(gold_answer: str) -> str:
    """Create an adversarial hallucinated variant by swapping an entity or perturbing a number."""
    out = _swap_entities(gold_answer)
    if out == gold_answer:
        out = _perturb_number(gold_answer)
    return out


def generate_adversarial_rows(rows: List[Dict]) -> List[Dict]:
    adv = []
    for r in rows:
        ga = str(r.get("gold_answer", ""))
        if not ga:
            continue
        perturbed = make_adversarial(ga)
        if perturbed != ga:
            newr = dict(r)
            newr["generated_answer"] = perturbed
            newr["hallucination_label"] = "hallucinated"
            newr["id"] = f"adv_{r.get('id')}"
            adv.append(newr)
    return adv
