"""Retrieval metrics: Top-k accuracy (hit@k) and MRR.

A question can have several correct articles (gold_articles "mehnat_kodeksi:161;mehnat_kodeksi:162").
A hit means ANY gold article appears in the top k.
"""
from __future__ import annotations


def parse_gold(gold_law: str, gold_articles: str) -> set[str]:
    """'mehnat_kodeksi', '161; 162' -> {'mehnat_kodeksi:161', 'mehnat_kodeksi:162'}.
    Items that already contain ':' keep their own law: 'istemolchilar_huquqlari:15'."""
    out = set()
    for item in str(gold_articles).replace(",", ";").split(";"):
        item = item.strip()
        if not item or item.lower() == "nan":
            continue
        out.add(item if ":" in item else f"{gold_law.strip()}:{item}")
    return out


def first_hit_rank(ranked_keys: list[str], gold: set[str]) -> int | None:
    for i, key in enumerate(ranked_keys, start=1):
        if key in gold:
            return i
    return None


def summarize(ranks: list[int | None], ks=(1, 3, 5), mrr_at: int = 10) -> dict:
    n = len(ranks)
    if n == 0:
        return {}
    res = {f"top{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks}
    res[f"mrr@{mrr_at}"] = sum(1 / r for r in ranks if r is not None and r <= mrr_at) / n
    res["n"] = n
    return res
