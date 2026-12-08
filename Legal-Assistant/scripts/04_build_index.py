"""Precompute chunk embeddings for the app, so the server starts in seconds.

Usage:
    python scripts/04_build_index.py --model intfloat/multilingual-e5-base
Writes index/embeddings.npy and index/model.txt. Rerun whenever chunks.jsonl changes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uzlaw.retrieval import DenseRetriever, load_chunks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intfloat/multilingual-e5-base")
    args = ap.parse_args()

    out = ROOT / "index"
    out.mkdir(exist_ok=True)
    r = DenseRetriever(load_chunks(ROOT / "data/processed/chunks.jsonl"), args.model)
    r.save_index(out / "embeddings.npy")
    (out / "model.txt").write_text(args.model, encoding="utf-8")
    print(f"saved {r.emb.shape} embeddings for {args.model}")


if __name__ == "__main__":
    main()
