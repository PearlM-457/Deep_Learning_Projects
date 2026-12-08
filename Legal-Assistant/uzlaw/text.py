"""Text helpers for Uzbek (Latin script).

Uzbek text on the web uses many different apostrophe characters:
o'  oʻ  o‘  o`  oʼ ...  A user types "o'z", lex.uz writes "oʻz". If we don't unify them,
keyword search (BM25) treats them as different words. Embedding models are more forgiving,
but normalizing still helps.
"""
from __future__ import annotations

import re
import unicodedata

_APOSTROPHES = {
    "ʻ": "'",  # ʻ  modifier letter turned comma (official o‘ / g‘)
    "ʼ": "'",  # ʼ  modifier letter apostrophe (tutuq belgisi)
    "‘": "'",  # ‘
    "’": "'",  # ’
    "`": "'",  # `
    "´": "'",  # ´
}
_APOS_RE = re.compile("|".join(map(re.escape, _APOSTROPHES)))
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9']+")


def normalize_apostrophes(text: str) -> str:
    return _APOS_RE.sub(lambda m: _APOSTROPHES[m.group(0)], text)


def clean_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def normalize(text: str) -> str:
    """Display-safe normalization: unicode NFKC, one apostrophe style, single spaces."""
    text = unicodedata.normalize("NFKC", text)
    return clean_ws(normalize_apostrophes(text))


def normalize_for_search(text: str) -> str:
    """Normalization for keyword matching: also lowercase."""
    return normalize(text).lower()


def tokenize(text: str) -> list[str]:
    """Simple tokenizer for BM25 (keeps o', g' inside words)."""
    return [t.strip("'") for t in _TOKEN_RE.findall(normalize_for_search(text)) if t.strip("'")]
