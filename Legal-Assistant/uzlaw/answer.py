"""Turn retrieved articles into an answer.

Always: the matching articles with the best paragraph highlighted + lex.uz link (the proof).
Optional: if LLM_API_KEY is set, an OpenAI-compatible chat model (e.g. Gemini via its
OpenAI-compatible endpoint) writes a SHORT plain-Uzbek answer on top, using ONLY those
articles and citing them as [1], [2].

Settings:
    LLM_API_KEY            key (Google AI Studio key for Gemini)
    LLM_BASE_URL           e.g. https://generativelanguage.googleapis.com/v1beta/openai/
    LLM_MODEL              e.g. gemini-3.8-flash
    LLM_REASONING_EFFORT   optional, e.g. "low" (Gemini 3 thinking models: faster, cheaper)
"""
from __future__ import annotations

import os
import sys

from .text import tokenize

DISCLAIMER = ("Bu yuridik maslahat emas. Javob topilgan qonun moddalariga asoslangan; "
              "aniq vaziyatingiz uchun yurist bilan maslahatlashing.")
NOT_FOUND = "Qamrab olingan qonunlarda bu savolga mos modda topilmadi. Savolni boshqacha yozib ko'ring."


def best_paragraph(question: str, text: str) -> str:
    """Paragraph of the chunk sharing the most words with the question (simple, transparent)."""
    q = set(tokenize(question))
    paras = [p for p in text.split("\n")[1:] if p.strip()] or text.split("\n")
    return max(paras, key=lambda p: len(q & set(tokenize(p))))


def short_law(title: str) -> str:
    return title.replace("O'zbekiston Respublikasining ", "")


def citation(hit: dict) -> str:
    title = f" {hit['article_title']}" if hit.get("article_title") else ""
    return f"{short_law(hit['law_title'])}, {hit['article_no']}-modda.{title}"


def sources_markdown(question: str, hits: list[dict]) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"**[{i}] {citation(h)}**  \n> {best_paragraph(question, h['text'])}  \n"
                     f"[lex.uz'da ochish]({h['url']})\n")
    return "\n".join(lines)


def extractive_answer(question: str, hits: list[dict]) -> str:
    if not hits:
        return NOT_FOUND
    return "Savolingizga eng mos moddalar:\n\n" + sources_markdown(question, hits)


SYSTEM_PROMPT = """Sen oddiy odamlarga O'zbekiston qonunlarini tushuntiradigan yordamchisan.
Qoidalar:
- Faqat berilgan MODDALAR asosida javob ber. O'zingdan qonun, raqam, muddat yoki summa to'qima.
- Juda qisqa yoz: 2-4 ta oddiy gap. Yuridik atamalarni oddiy so'zlar bilan ayt.
- Birinchi gapda savolga to'g'ridan-to'g'ri javob ber (ha/yo'q, qancha, qachon).
- Keyin odam amalda nima qilishi mumkinligini bir gapda ayt, agar moddalarda bu bor bo'lsa.
- Har bir fikrdan keyin manbani [1], [2] ko'rinishida yoz.
- Agar moddalarda javob bo'lmasa, faqat shuni yoz: "Topilgan moddalarda bu savolga aniq javob yo'q."
- "Yuristga murojaat qiling" kabi ogohlantirish yozma: u alohida ko'rsatiladi."""


def llm_answer(question: str, hits: list[dict]) -> str | None:
    """Short plain-language answer, or None when no LLM is configured or the call fails."""
    key = os.getenv("LLM_API_KEY")
    if not key or not hits:
        return None
    import requests

    context = "\n\n".join(f"[{i}] {citation(h)}\n{h['text']}" for i, h in enumerate(hits, 1))
    body = {
        "model": os.getenv("LLM_MODEL", "gemini-3.8-flash"),
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"MODDALAR:\n{context}\n\nSAVOL: {question}"},
        ],
    }
    if os.getenv("LLM_REASONING_EFFORT"):
        body["reasoning_effort"] = os.getenv("LLM_REASONING_EFFORT")
    base = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    try:
        r = requests.post(base.rstrip("/") + "/chat/completions",
                          headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:  # noqa: BLE001 - never break the app because of the optional LLM
        detail = getattr(getattr(e, "response", None), "text", "")[:300]
        print(f"[llm_answer] failed: {e} {detail}", file=sys.stderr)
        return None
