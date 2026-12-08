"""Publish the app to a Hugging Face Space (Docker, free CPU). No git needed.

Usage (after scripts/04_build_index.py, logged in with `huggingface-cli login` or notebook_login()):
    python scripts/06_deploy_space.py                       # -> <your-username>/huquqiy-yordamchi
    python scripts/06_deploy_space.py --space me/my-space
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: Huquqiy Yordamchi
emoji: ⚖️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Uzbek labor & small-business law search (Uzbek)
---

# Huquqiy Yordamchi

Ask a question about Uzbek labor law, consumer rights or entrepreneurship in plain Uzbek and get the
matching articles of the law with links to lex.uz. Web demo at `/demo`, API docs at `/docs`.

Not legal advice.
"""

FILES = ["Dockerfile", "requirements-app.txt", "app.py", "uzlaw/*.py", "data/processed/*", "index/*"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", help="user/space-name (default: <you>/huquqiy-yordamchi)")
    args = ap.parse_args()

    if not (ROOT / "index" / "embeddings.npy").exists():
        sys.exit("index/embeddings.npy is missing: run scripts/04_build_index.py first")

    from huggingface_hub import HfApi

    api = HfApi()
    space = args.space or f"{api.whoami()['name']}/huquqiy-yordamchi"
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_file(path_or_fileobj=SPACE_README.encode("utf-8"), path_in_repo="README.md",
                    repo_id=space, repo_type="space")
    api.upload_folder(folder_path=str(ROOT), repo_id=space, repo_type="space", allow_patterns=FILES,
                      commit_message="Deploy Huquqiy Yordamchi")
    print(f"Space: https://huggingface.co/spaces/{space}")
    print("The first build takes ~5-10 minutes (installing PyTorch). Watch the 'Logs' tab.")


if __name__ == "__main__":
    main()
