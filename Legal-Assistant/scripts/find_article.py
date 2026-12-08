"""Labeling helper: find which article answers your question (keyword search over the corpus).

Usage:
    python scripts/find_article.py "oylik kechiktirilsa"
    python scripts/find_article.py "mahsulotni qaytarish" --law istemolchilar_huquqlari -k 15

Read the candidates, open the lex.uz link of the best one, and write its number into
data/questions/test_questions.csv (gold_law + gold_articles). Don't trust the search blindly:
the whole point of the test set is that YOU decide the correct answer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uzlaw.retrieval import BM25Retriever, load_chunks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--law", nargs="*", help="limit to these law slugs")
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()

    r = BM25Retriever(load_chunks(ROOT / "data/processed/chunks.jsonl"))
    for i, h in enumerate(r.search(args.query, k=args.k, laws=set(args.law) if args.law else None), 1):
        body = h["text"].split("\n", 1)[-1].replace("\n", " ")
        print(f"{i:>2}. [{h['law_slug']}] {h['article_no']}-modda. {h['article_title']}  (score {h['score']:.1f})")
        print(f"    {body[:220]}...")
        print(f"    {h['url']}\n")


if __name__ == "__main__":
    main()
