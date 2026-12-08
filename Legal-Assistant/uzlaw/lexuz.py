"""Download and parse legal acts from lex.uz (the national legislation database).

Page structure (server-rendered, /uz/acts/<id> gives Latin script):

    <div class="ACT_TITLE"><div id="-142863">OʻZBEKISTON RESPUBLIKASINING MEHNAT KODEKSI</div></div>
    <div class="COMMENT"> ... LexUZ sharhi (editor's note) ... </div>
    <div class="ACT_TEXT"><div id="-4674358"><strong>1-modda.</strong> Matn ...</div></div>

Every content block is  <div class="SOMETHING"><div id="...">text</div></div>.
We don't rely on exact class names for article headings (they differ between acts);
instead we read blocks in order and recognise headings by their text: "12-modda.", "3-bob.", "II BO'LIM".
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from bs4 import BeautifulSoup, Tag

from .text import clean_ws, normalize

BASE_URL = "https://lex.uz"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (educational NLP capstone; uz-legal-assistant)",
    "Accept-Language": "uz,en;q=0.8",
}

# Blocks that are NOT the law's own text.
SKIP_CLASSES = {
    "COMMENT", "COMMENTLEXUZ", "FOOTNOTE", "INDEXES", "INDEXES_ON_REF",
    "GRIF_PARLAMENT", "OFFICIAL_SOUR_TEXT", "PUBLICATION_ORIGIN", "ACT_FORM",
}

_SUP_MARK = "^"
# "12-modda." / "12^1-modda." / "12 - modda"
ARTICLE_RE = re.compile(r"^(\d+(?:\^\d+)?)\s*-\s*modda(?=[.\s]|$)\.?\s*(.*)$", re.IGNORECASE)
CHAPTER_RE = re.compile(r"^((?:[IVXLC]+)|\d+)\s*-?\s*bob(?=[.\s]|$)\.?\s*(.*)$", re.IGNORECASE)
SECTION_RE = re.compile(r"^((?:[IVXLC]+)|\d+)\s*-?\s*bo'lim(?=[.\s]|$)\.?\s*(.*)$", re.IGNORECASE)
REPEALED_RE = re.compile(r"kuchini\s+yo'q", re.IGNORECASE)

_BLOCK_CLASS_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")

# Editorial amendment notes inside the text, e.g.
# "(106-moddaning birinchi qismi ... O'RQ-1030-sonli Qonuni tahririda — Qonunchilik ma'lumotlari milliy bazasi, ...)"
AMENDMENT_NOTE_RE = re.compile(
    r"^\(.*(tahririda|bilan o'zgartirilgan|bilan kiritilgan|chiqarib tashlangan|bilan to'ldirilgan|"
    r"kuchini yo'qotgan|Qonunchilik ma'lumotlari milliy bazasi|qonun hujjatlari to'plami|QHT|-sonli (Qonun|Farmon|qaror)).*\)\.?$",
    re.IGNORECASE,
)

MAX_HEADING_CHARS = 300  # a block longer than this is body text, even if it starts with "N-modda"


def act_url(doc_id: str, lang: str = "uz") -> str:
    return f"{BASE_URL}/{lang}/acts/{doc_id}"


def doc_url(doc_id: str, anchor: str | None = None) -> str:
    url = f"{BASE_URL}/uz/docs/{doc_id}"
    return f"{url}#{anchor}" if anchor else url


def fetch_act_html(doc_id: str, retries: int = 3, timeout: int = 40, pause: float = 3.0) -> str:
    """Download the act page. Raises RuntimeError if all retries fail."""
    import requests  # imported here so parsing works without network libraries

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(act_url(doc_id), headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            r.encoding = "utf-8"
            return r.text
        except Exception as e:  # noqa: BLE001 - we retry on anything network related
            last_err = e
            time.sleep(pause * attempt)
    raise RuntimeError(f"Could not download {act_url(doc_id)}: {last_err}")


@dataclass
class Article:
    law_slug: str
    law_title: str
    doc_id: str
    article_no: str            # "12" or "12^1"
    article_title: str
    text: str
    section: str = ""
    chapter: str = ""
    anchor: str = ""           # lex.uz element id, used to deep-link to the article
    repealed: bool = False
    paragraphs: list[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        return doc_url(self.doc_id, self.anchor or None)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("paragraphs")
        d["url"] = self.url
        return d


@dataclass
class ParsedAct:
    page_title: str
    act_title: str
    repealed: bool
    articles: list[Article]


def _block_text(inner: Tag) -> str:
    # Turn superscripts into "^": "34<sup>1</sup>-modda" -> "34^1-modda" (otherwise it reads "341-modda")
    for sup in inner.find_all("sup"):
        sup.replace_with(f"{_SUP_MARK}{sup.get_text(strip=True)}")
    text = normalize(inner.get_text(" "))
    return re.sub(r"(\d)\s*\^\s*(\d)", r"\1^\2", text)


def _iter_blocks(soup: BeautifulSoup):
    """Yield (class_name, element_id, text, inner_tag) for every content block, in page order."""
    for outer in soup.find_all("div", class_=True):
        cls = outer.get("class", [""])[0]
        if not _BLOCK_CLASS_RE.match(cls):      # lex.uz content classes are UPPER_CASE
            continue
        inner = outer.find("div", id=True, recursive=False)
        if inner is None or inner.find("div", id=True):  # skip containers of other blocks
            continue
        yield cls, inner.get("id", ""), inner


def parse_act(html: str, law_slug: str, law_title: str, doc_id: str) -> ParsedAct:
    soup = BeautifulSoup(html, "html.parser")
    page_title = clean_ws(soup.title.get_text(" ")) if soup.title else ""
    page_title = normalize(page_title)

    act_title = ""
    repealed = bool(REPEALED_RE.search(page_title))
    section = chapter = ""
    articles: list[Article] = []
    current: Article | None = None

    def close_current():
        if current is not None:
            current.text = "\n".join(current.paragraphs).strip()
            body = current.text or current.article_title
            # "16-modda. Kuchini yo'qotgan" style articles
            current.repealed = bool(REPEALED_RE.search(body)) and len(body) < 300
            articles.append(current)

    for cls, el_id, inner in _iter_blocks(soup):
        if cls in SKIP_CLASSES:
            # Editor notes before the first article may say the whole act is repealed
            if cls == "COMMENT" and not articles and current is None:
                if REPEALED_RE.search(normalize(inner.get_text(" "))):
                    repealed = True
            continue

        strong = inner.find(["strong", "b"])
        strong_text = _block_text(strong) if strong else ""
        text = _block_text(inner)
        if not text:
            continue

        if cls == "ACT_TITLE" and not act_title:
            act_title = text
            continue

        # Article heading: either the whole (short) block, or a <strong>N-modda.</strong> prefix
        m = ARTICLE_RE.match(strong_text) if strong_text else None
        inline_rest = ""
        if m:
            heading_no = m.group(1)
            heading_title = m.group(2).strip(" .")
            inline_rest = text[len(strong_text):].strip() if text.startswith(strong_text) else ""
        else:
            m = ARTICLE_RE.match(text) if len(text) <= MAX_HEADING_CHARS else None
            if m:
                heading_no, heading_title = m.group(1), m.group(2).strip(" .")

        if m:
            close_current()
            current = Article(
                law_slug=law_slug, law_title=law_title, doc_id=doc_id,
                article_no=heading_no, article_title=heading_title, text="",
                section=section, chapter=chapter, anchor=el_id,
            )
            if inline_rest:
                current.paragraphs.append(inline_rest)
            continue

        if len(text) <= MAX_HEADING_CHARS:
            cm = CHAPTER_RE.match(text)
            if cm:
                close_current(); current = None
                chapter = text
                continue
            sm = SECTION_RE.match(text)
            if sm:
                close_current(); current = None
                section, chapter = text, ""
                continue

        if AMENDMENT_NOTE_RE.match(text):
            continue
        if current is not None:
            current.paragraphs.append(text)
        # text before the first article (preamble) is ignored on purpose

    close_current()
    return ParsedAct(page_title=page_title, act_title=act_title, repealed=repealed, articles=articles)


def in_ranges(article_no: str, ranges: list[str] | None) -> bool:
    """article_ranges like ["1-30", "461-470", "55"]; "12^1" counts as 12."""
    if not ranges:
        return True
    n = int(article_no.split("^")[0])
    for r in ranges:
        r = str(r)
        lo, _, hi = r.partition("-")
        if int(lo) <= n <= int(hi or lo):
            return True
    return False
