"""Step 1: download the laws listed in configs/sources.yaml into data/raw/<slug>.html

Usage:
    python scripts/01_scrape.py            # download missing files
    python scripts/01_scrape.py --force    # re-download everything (laws get amended!)

If lex.uz blocks the script (captcha / timeout), open the printed URL in your browser,
press Ctrl+S ("Web page, HTML only") and save it as data/raw/<slug>.html. Step 2 works the same.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uzlaw.lexuz import act_url, fetch_act_html  # noqa: E402

RAW = ROOT / "data" / "raw"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    ap.add_argument("--only", nargs="*", help="slugs to download (default: all enabled)")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    sources = yaml.safe_load((ROOT / "configs" / "sources.yaml").read_text(encoding="utf-8"))["sources"]

    for s in sources:
        if args.only and s["slug"] not in args.only:
            continue
        if not s.get("enabled") or not s.get("doc_id"):
            print(f"- skip {s['slug']} (disabled or no doc_id)")
            continue
        out = RAW / f"{s['slug']}.html"
        if out.exists() and not args.force:
            print(f"- have {out.name}")
            continue
        print(f"- downloading {s['slug']}  {act_url(s['doc_id'])}")
        try:
            html = fetch_act_html(s["doc_id"])
        except RuntimeError as e:
            print(f"  ! {e}\n  -> save the page manually as {out}")
            continue
        if "modda" not in html:
            print("  ! page has no 'modda' text (captcha or wrong id?). Check it in a browser.")
        out.write_text(html, encoding="utf-8")
        print(f"  saved {len(html) / 1e6:.1f} MB")
        time.sleep(2)  # be polite to the government server


if __name__ == "__main__":
    main()
