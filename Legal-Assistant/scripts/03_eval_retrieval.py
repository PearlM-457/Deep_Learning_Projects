"""Step 3: compare retrievers on your labeled questions (the core result of the project).

Usage (Colab T4 recommended for the dense models):
    python scripts/03_eval_retrieval.py
    python scripts/03_eval_retrieval.py --models bm25 intfloat/multilingual-e5-base

Outputs:
    results/retrieval_results.csv     one row per model: top1, top3, top5, mrr@10 (overall + per audience)
    results/errors_<model>.jsonl      questions where the gold article was not in the top 3 -> read them!
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uzlaw.metrics import first_hit_rank, parse_gold, summarize  # noqa: E402
from uzlaw.retrieval import BM25Retriever, DenseRetriever, load_chunks  # noqa: E402

DEFAULT_MODELS = [
    "bm25",                                            # keyword baseline, no neural network
    "sentence-transformers/all-MiniLM-L6-v2",          # the course's model (English-only)
    "intfloat/multilingual-e5-base",                   # multilingual, 100+ languages
    "alphaedge-ai/multilingual-e5-base-uzs-16384",     # same model, vocabulary trimmed for Uzbek
]


def load_questions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).fillna("")
    df = df[df["question"].str.strip() != ""]
    df["gold"] = [parse_gold(l, a) for l, a in zip(df["gold_law"], df["gold_articles"])]
    unlabeled = df["gold"].map(len) == 0
    if unlabeled.any():
        print(f"! {unlabeled.sum()} questions have no gold article yet -> ignored")
    return df[~unlabeled].reset_index(drop=True)


def evaluate(retriever, df: pd.DataFrame, k: int = 10) -> tuple[list, list]:
    ranks, errors = [], []
    for _, row in df.iterrows():
        hits = retriever.search(row["question"], k=k)
        keys = [h["article_key"] for h in hits]
        r = first_hit_rank(keys, row["gold"])
        ranks.append(r)
        if r is None or r > 3:
            errors.append({"qid": row["qid"], "question": row["question"], "gold": sorted(row["gold"]),
                           "rank": r, "top3": [f"{h['article_key']} | {h['article_title']}" for h in hits[:3]]})
    return ranks, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(ROOT / "data/processed/chunks.jsonl"))
    ap.add_argument("--questions", default=str(ROOT / "data/questions/test_questions.csv"))
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(args.chunks)
    df = load_questions(Path(args.questions))
    print(f"{len(chunks)} chunks, {len(df)} labeled questions\n")

    rows = []
    for name in args.models:
        print(f"=== {name}")
        retriever = BM25Retriever(chunks) if name == "bm25" else DenseRetriever(chunks, name)
        ranks, errors = evaluate(retriever, df)
        row = {"model": name, **summarize(ranks)}
        for aud in sorted(set(df.get("audience", pd.Series(dtype=str))) - {""}):
            mask = (df["audience"] == aud).tolist()
            sub = summarize([r for r, m in zip(ranks, mask) if m])
            row[f"top3_{aud}"] = sub.get("top3")
        rows.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})

        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        with open(out / f"errors_{safe}.jsonl", "w", encoding="utf-8") as f:
            for e in errors:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    res = pd.DataFrame(rows).sort_values("top3", ascending=False)
    res.to_csv(out / "retrieval_results.csv", index=False)
    print("\n", res.to_string(index=False))


if __name__ == "__main__":
    main()
