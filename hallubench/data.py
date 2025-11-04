import pandas as pd
from typing import List, Dict

REQUIRED_COLUMNS = [
    "id",
    "query",
    "context",
    "generated_answer",
    "gold_answer",
    "hallucination_label",
]


def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    # Normalize text columns to string
    for c in ["query", "context", "generated_answer", "gold_answer", "hallucination_label"]:
        df[c] = df[c].astype(str).fillna("")
    return df


def add_query_complexity(df: pd.DataFrame) -> pd.DataFrame:
    # Simple proxy: query length (tokens)
    df = df.copy()
    df["query_len"] = df["query"].apply(lambda x: len(str(x).split()))
    return df
