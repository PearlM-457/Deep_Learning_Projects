"""Optional: fine-tune an embedding model on law articles (no test questions are used!).

Training pairs are built from the corpus itself:
    query    = "<article title>"          (short, question-like)
    positive = a chunk of that article
MultipleNegativesRankingLoss treats the other chunks in the batch as negatives.
This teaches the model the legal vocabulary and what each article is about,
without ever seeing the hand-written test questions -> the evaluation stays fair.

Usage (Colab T4, ~2-4 min):
    python scripts/05_finetune.py --base intfloat/multilingual-e5-base --out models/e5-base-uzlaw
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uzlaw.retrieval import _prefixes, load_chunks  # noqa: E402
from uzlaw.text import normalize  # noqa: E402


def build_pairs(chunks: list[dict]) -> list[tuple[str, str]]:
    pairs = []
    for c in chunks:
        title = c.get("article_title", "").strip()
        if len(title.split()) < 2:          # untitled / one-word titles teach nothing
            continue
        body = c["text"].split("\n", 1)[-1]  # drop the header that already contains the title
        pairs.append((title, body))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="intfloat/multilingual-e5-base")
    ap.add_argument("--out", default=str(ROOT / "models/e5-base-uzlaw"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    random.seed(42)
    q_pre, p_pre = _prefixes(args.base)
    pairs = build_pairs(load_chunks(ROOT / "data/processed/chunks.jsonl"))
    random.shuffle(pairs)
    print(f"{len(pairs)} training pairs, e.g. {pairs[0][0]!r}")

    examples = [InputExample(texts=[q_pre + normalize(q), p_pre + normalize(p)]) for q, p in pairs]
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch)

    model = SentenceTransformer(args.base)
    model.max_seq_length = 384
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(train_objectives=[(loader, loss)], epochs=args.epochs,
              warmup_steps=int(0.1 * len(loader) * args.epochs), show_progress_bar=True)
    model.save(args.out)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
