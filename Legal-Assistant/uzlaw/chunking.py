"""Split articles into retrieval chunks.

Embedding models read at most ~512 tokens, and Uzbek words split into many tokens,
so long articles are cut into pieces of ~max_words words (on paragraph boundaries).
Every chunk starts with a header ("Mehnat kodeksi, 161-modda. <title>") so that
even a chunk from the middle of an article knows which law and article it belongs to.
"""
from __future__ import annotations


def _header(a: dict) -> str:
    title = f" {a['article_title']}." if a.get("article_title") else ""
    return f"{a['law_title']}, {a['article_no']}-modda.{title}"


def chunk_article(a: dict, max_words: int = 220) -> list[dict]:
    header = _header(a)
    paragraphs = [p for p in a["text"].split("\n") if p.strip()] or [a.get("article_title", "")]

    pieces: list[list[str]] = [[]]
    count = 0
    for p in paragraphs:
        words = p.split()
        # a single very long paragraph is cut by words
        while len(words) > max_words:
            if pieces[-1]:
                pieces.append([])
            pieces[-1].append(" ".join(words[:max_words]))
            pieces.append([])
            words = words[max_words:]
            count = 0
        if count + len(words) > max_words and pieces[-1]:
            pieces.append([])
            count = 0
        if words:
            pieces[-1].append(" ".join(words))
            count += len(words)

    chunks = []
    for i, piece in enumerate(p for p in pieces if p):
        body = "\n".join(piece)
        chunks.append({
            "chunk_id": f"{a['law_slug']}:{a['article_no']}:{i}",
            "law_slug": a["law_slug"],
            "law_title": a["law_title"],
            "article_no": a["article_no"],
            "article_title": a.get("article_title", ""),
            "chapter": a.get("chapter", ""),
            "url": a["url"],
            "text": f"{header}\n{body}",
        })
    return chunks
