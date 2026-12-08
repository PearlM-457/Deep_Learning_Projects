"""Step 2: parse data/raw/*.html into articles and retrieval chunks.

Outputs:
    data/processed/articles.jsonl   one line per article (modda)
    data/processed/chunks.jsonl     one line per chunk (what the search model indexes)
    data/processed/corpus_stats.json

Usage:
    python scripts/02_build_corpus.py [--max-words 220]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uzlaw.chunking import chunk_article  # noqa: E402
from uzlaw.lexuz import in_ranges, parse_act  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-words", type=int, default=220)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    sources = yaml.safe_load((ROOT / "configs" / "sources.yaml").read_text(encoding="utf-8"))["sources"]
    as_of = date.today().isoformat()

    articles, chunks, stats = [], [], {"as_of": as_of, "laws": {}}
    for s in sources:
        path = RAW / f"{s['slug']}.html"
        if not s.get("enabled") or not path.exists():
            continue
        act = parse_act(path.read_text(encoding="utf-8"), s["slug"], s["title"], s["doc_id"])
        if act.repealed:
            print(f"! {s['slug']}: lex.uz marks this act as NOT in force -> skipped. ({act.page_title})")
            continue

        kept = [a for a in act.articles if not a.repealed and in_ranges(a.article_no, s.get("article_ranges"))]
        n_repealed = sum(a.repealed for a in act.articles)
        for a in kept:
            d = a.to_dict()
            d["audience"] = s.get("audience", [])
            d["as_of"] = as_of
            articles.append(d)
            for c in chunk_article(d, max_words=args.max_words):
                c["audience"] = d["audience"]
                c["as_of"] = as_of
                chunks.append(c)

        n_chunks = sum(c["law_slug"] == s["slug"] for c in chunks)
        stats["laws"][s["slug"]] = {
            "title_on_page": act.act_title or act.page_title,
            "articles_found": len(act.articles),
            "repealed_articles_skipped": n_repealed,
            "articles_kept": len(kept),
            "chunks": n_chunks,
        }
        print(f"+ {s['slug']}: {len(act.articles)} articles found, {len(kept)} kept, "
              f"{n_repealed} repealed, {n_chunks} chunks")
        if not act.articles:
            print("  ! 0 articles: the saved HTML is probably a captcha/error page. Re-download it.")

    def dump(rows, name):
        with open(OUT / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(articles, "articles.jsonl")
    dump(chunks, "chunks.jsonl")
    (OUT / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    words = [len(c["text"].split()) for c in chunks] or [0]
    print(f"\nTotal: {len(articles)} articles, {len(chunks)} chunks, "
          f"avg {sum(words) / len(words):.0f} words/chunk, max {max(words)}")


if __name__ == "__main__":
    main()
