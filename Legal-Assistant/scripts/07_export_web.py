"""Export the corpus + embeddings for the static website in docs/ (GitHub Pages).

The browser runs the ONNX copy of the same model (Xenova/<name>) with Transformers.js,
so the article embeddings computed here and the question embedding computed in the
browser live in the same vector space.

Usage (Colab):
    python scripts/07_export_web.py                                   # multilingual-e5-small (fast in browser)
    python scripts/07_export_web.py --model intfloat/multilingual-e5-base
    python scripts/07_export_web.py --no-embeddings                   # keyword search only (no model)

Writes docs/data/{chunks.json, embeddings.bin, meta.json}.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from uzlaw.retrieval import _prefixes, load_chunks  # noqa: E402
from uzlaw.text import normalize  # noqa: E402

OUT = ROOT / "docs" / "data"


def collect_results() -> list[dict]:
    """All results/**/retrieval_results.csv rows, one per model (best row wins)."""
    import pandas as pd

    frames = [pd.read_csv(p) for p in glob.glob(str(ROOT / "results" / "**" / "retrieval_results.csv"), recursive=True)]
    if not frames:
        return []
    df = pd.concat(frames).sort_values("top3", ascending=False).drop_duplicates("model")
    keep = [c for c in ["model", "top1", "top3", "top5", "mrr@10", "n"] if c in df.columns]
    return json.loads(df[keep].to_json(orient="records"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--web-model", help="Transformers.js model id (default: Xenova/<model name>)")
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--github-url", default="")
    ap.add_argument("--author-url", default="")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(ROOT / "data/processed/chunks.jsonl")
    web_chunks = [{
        "law": c["law_slug"], "law_title": c["law_title"], "no": c["article_no"],
        "title": c.get("article_title", ""), "url": c["url"], "text": normalize_lines(c["text"]),
    } for c in chunks]
    (OUT / "chunks.json").write_text(json.dumps(web_chunks, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    q_pre, p_pre = _prefixes(args.model)
    dim = 0
    if not args.no_embeddings:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.model)
        emb = model.encode([p_pre + normalize(c["text"]) for c in chunks], batch_size=32,
                           normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
        emb.astype("<f4").tofile(OUT / "embeddings.bin")
        dim = int(emb.shape[1])
    elif (OUT / "embeddings.bin").exists():
        (OUT / "embeddings.bin").unlink()

    sources = yaml.safe_load((ROOT / "configs/sources.yaml").read_text(encoding="utf-8"))["sources"]
    present = {c["law_slug"] for c in chunks}
    stats_path = ROOT / "data/processed/corpus_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    qpath = ROOT / "data/questions/test_questions.csv"
    n_questions = 0
    if qpath.exists():
        import pandas as pd
        qdf = pd.read_csv(qpath, dtype=str).fillna("")
        n_questions = int((qdf["gold_articles"].str.strip() != "").sum())

    meta = {
        "model": args.model,
        "web_model": None if args.no_embeddings else (args.web_model or "Xenova/" + args.model.split("/")[-1]),
        "query_prefix": q_pre,
        "dim": dim,
        "n_chunks": len(chunks),
        "n_articles": len({(c["law_slug"], c["article_no"]) for c in chunks}),
        "n_questions": n_questions,
        "as_of": stats.get("as_of") or max(c.get("as_of", "") for c in chunks),
        "laws": [{"slug": s["slug"], "title": s["title"], "audience": s.get("audience", [])}
                 for s in sources if s["slug"] in present],
        "results": collect_results(),
        "github_url": args.github_url,
        "author_url": args.author_url,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"docs/data written: {len(chunks)} chunks, dim={dim}, web model={meta['web_model']}")


def normalize_lines(text: str) -> str:
    return "\n".join(normalize(line) for line in text.split("\n"))


if __name__ == "__main__":
    main()
