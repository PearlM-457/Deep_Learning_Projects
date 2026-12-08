import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uzlaw.chunking import chunk_article  # noqa: E402
from uzlaw.lexuz import in_ranges, parse_act  # noqa: E402
from uzlaw.metrics import first_hit_rank, parse_gold, summarize  # noqa: E402
from uzlaw.retrieval import BM25Retriever  # noqa: E402
from uzlaw.text import normalize_for_search, tokenize  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


def _sample():
    html = (FIX / "sample_act.html").read_text(encoding="utf-8")
    return parse_act(html, "sinov", "Sinov qonuni", "-999")


def test_articles_are_split_correctly():
    act = _sample()
    nos = [a.article_no for a in act.articles]
    assert nos == ["1", "2", "2^1", "3", "4"]
    assert act.act_title == "SINOV QONUNI TO'G'RISIDA"
    assert not act.repealed


def test_body_text_and_skipped_blocks():
    a1 = _sample().articles[0]
    assert a1.article_title == "Qonunning maqsadi"
    assert "oylikni o'z vaqtida" in a1.text           # apostrophes normalized
    assert "Oldingi" not in a1.text and "LexUZ" not in a1.text  # editor notes skipped
    assert "tahririda" not in a1.text                  # amendment notes skipped
    assert a1.anchor == "-7" and a1.url.endswith("/uz/docs/-999#-7")


def test_inline_strong_heading_and_superscript():
    arts = {a.article_no: a for a in _sample().articles}
    assert arts["2"].article_title == ""
    assert arts["2"].text.startswith("Mehnat ta'tili kamida 21")
    assert "3-modda talablari" in arts["2"].text      # reference inside text is not a new article
    assert arts["2^1"].article_title == "Masofaviy ish"
    assert "izoh" not in arts["2^1"].text              # footnote skipped


def test_chapters_and_repealed_articles():
    arts = {a.article_no: a for a in _sample().articles}
    assert arts["1"].chapter == "1-bob. Asosiy qoidalar"
    assert arts["1"].section.startswith("I BO'LIM")
    assert arts["4"].chapter == "2-bob. Yakunlovchi qoidalar"
    assert arts["3"].repealed and not arts["4"].repealed


def test_repealed_act_detected():
    html = (FIX / "repealed_act.html").read_text(encoding="utf-8")
    assert parse_act(html, "eski", "Eski", "-1").repealed


def test_in_ranges():
    assert in_ranges("5", None)
    assert in_ranges("12^1", ["10-15"])
    assert in_ranges("55", ["1-3", "55"])
    assert not in_ranges("16", ["1-15"])


def test_chunking_long_article():
    a = {"law_slug": "x", "law_title": "X qonuni", "article_no": "7", "article_title": "Uzun",
         "url": "u", "text": "\n".join(["so'z " * 100] * 5)}
    chunks = chunk_article(a, max_words=220)
    assert len(chunks) == 3
    assert all(c["text"].startswith("X qonuni, 7-modda. Uzun.") for c in chunks)
    assert chunks[1]["chunk_id"] == "x:7:1"


def test_text_normalization():
    assert normalize_for_search("Oʻzbekiston ‘ish’") == "o'zbekiston 'ish'"
    assert tokenize("Taʼtil, oʻz xohishi!") == ["ta'til", "o'z", "xohishi"]


def test_metrics():
    gold = parse_gold("mehnat_kodeksi", "161; istemolchilar_huquqlari:15")
    assert gold == {"mehnat_kodeksi:161", "istemolchilar_huquqlari:15"}
    assert first_hit_rank(["a:1", "mehnat_kodeksi:161"], gold) == 2
    s = summarize([1, 2, None, 4])
    assert s["top1"] == 0.25 and s["top3"] == 0.5 and abs(s["mrr@10"] - (1 + 0.5 + 0.25) / 4) < 1e-9


def test_bm25_end_to_end():
    act = _sample()
    chunks = [c for a in act.articles if not a.repealed for c in chunk_article(a.to_dict())]
    r = BM25Retriever(chunks)
    top = r.search("oylik vaqtida to'lanmasa", k=3)
    assert top[0]["article_key"] == "sinov:1"
    assert len({h["article_key"] for h in top}) == len(top)  # collapsed to articles
    assert r.search("masofadan ishlash", k=1)[0]["article_no"] == "2^1"
