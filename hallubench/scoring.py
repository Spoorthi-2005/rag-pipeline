from typing import Dict, List
import pandas as pd


def aggregate_scores(df: pd.DataFrame, system_col: str = "system") -> Dict:
    """
    Expect df with columns: id, system, faithfulness, binary
    Returns macro averages per system and overall comparison.
    """
    out = {}
    for sys_name, g in df.groupby(system_col):
        out[sys_name] = {
            "mean_faithfulness": float(g["faithfulness"].mean()),
            "accuracy": float((g["binary"] == True).mean()),
            "n": int(len(g)),
        }
    # pairwise delta if we have both
    keys = list(out.keys())
    if len(keys) >= 2:
        a, b = keys[0], keys[1]
        out["delta"] = {
            "faithfulness": float(out[b]["mean_faithfulness"] - out[a]["mean_faithfulness"]),
            "accuracy": float(out[b]["accuracy"] - out[a]["accuracy"]),
        }
    return out


def label_from_score(score: float, threshold: float = 0.7) -> bool:
    return bool(score >= threshold)
