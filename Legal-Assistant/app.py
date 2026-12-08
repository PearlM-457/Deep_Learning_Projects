"""FastAPI + Gradio app: one server, API at /search /ask /health, web demo at /demo.

Run locally:
    uvicorn app:app --port 8000
    -> http://127.0.0.1:8000/demo     (web demo)
    -> http://127.0.0.1:8000/docs     (API docs)

Settings (environment variables):
    MODEL         embedding model name, or "bm25"     (default: the winner from results/)
    CHUNKS        path to chunks.jsonl                 (default: data/processed/chunks.jsonl)
    INDEX         precomputed embeddings .npy          (default: index/embeddings.npy)
    LLM_API_KEY   optional; enables the plain-language explanation
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import gradio as gr
import numpy as np
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from uzlaw.answer import DISCLAIMER, citation, extractive_answer, llm_answer, sources_markdown
from uzlaw.retrieval import BM25Retriever, DenseRetriever, load_chunks

ROOT = Path(__file__).resolve().parent
CHUNKS = os.getenv("CHUNKS", str(ROOT / "data/processed/chunks.jsonl"))
INDEX = Path(os.getenv("INDEX", str(ROOT / "index/embeddings.npy")))
_index_model = INDEX.parent / "model.txt"
# default model = the one the index was built with (written by scripts/04_build_index.py)
MODEL = os.getenv("MODEL") or (_index_model.read_text(encoding="utf-8").strip()
                               if _index_model.exists() else "intfloat/multilingual-e5-base")
MIN_SCORE = float(os.getenv("MIN_SCORE", "0"))  # below this, answer "not found"

chunks = load_chunks(CHUNKS)
if MODEL == "bm25":
    retriever = BM25Retriever(chunks)
else:
    model_file = INDEX.parent / "model.txt"
    index_ok = INDEX.exists() and model_file.exists() and model_file.read_text(encoding="utf-8").strip() == MODEL
    retriever = DenseRetriever(chunks, MODEL, emb=np.load(INDEX) if index_ok else None)

LAWS_BY_ROLE = {
    role: {c["law_slug"] for c in chunks if role in c.get("audience", [])}
    for role in ("xodim", "tadbirkor")
}
AS_OF = max((c.get("as_of", "") for c in chunks), default="")


def search(question: str, k: int = 3, role: str | None = None) -> list[dict]:
    laws = LAWS_BY_ROLE.get(role) if role else None
    hits = retriever.search(question, k=k, laws=laws or None)
    return [h for h in hits if h["score"] >= MIN_SCORE]


def public(h: dict) -> dict:
    return {
        "citation": citation(h), "law": h["law_slug"], "article_no": h["article_no"],
        "article_title": h["article_title"], "score": round(h["score"], 4),
        "text": h["text"], "url": h["url"],
    }


# ---------------- API ----------------
app = FastAPI(title="Huquqiy Yordamchi API", version="1.0")


class Savol(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=3, ge=1, le=10)
    role: Literal["xodim", "tadbirkor"] | None = None


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "chunks": len(chunks), "as_of": AS_OF}


@app.post("/search")
def search_endpoint(s: Savol):
    return {"results": [public(h) for h in search(s.question, s.k, s.role)], "as_of": AS_OF}


@app.post("/ask")
def ask_endpoint(s: Savol):
    hits = search(s.question, s.k, s.role)
    short = llm_answer(s.question, hits)
    return {
        "short_answer": short,                     # plain-language answer (null without LLM_API_KEY)
        "answer": short or extractive_answer(s.question, hits),
        "mode": "llm" if short else "extractive",
        "sources": [public(h) for h in hits],
        "as_of": AS_OF,
        "disclaimer": DISCLAIMER,
    }


# ---------------- Gradio demo ----------------
EXAMPLES = {
    "Men xodimman": [
        "Ish beruvchi oylikni kechiktirsa nima qilishim kerak?",
        "Yillik ta'til necha kun bo'ladi?",
        "Sifatsiz telefon sotib oldim, qaytarsam bo'ladimi?",
    ],
    "Men tadbirkorman": [
        "Mehnat shartnomasini yozma tuzmasdan ishga olish mumkinmi?",
        "Davlat organlari tadbirkorning ishiga aralashishi mumkinmi?",
        "Sotuvchi tovar haqida to'liq ma'lumot berishga majburmi?",
    ],
}
ROLE = {"Men xodimman": "xodim", "Men tadbirkorman": "tadbirkor"}


def demo_fn(question: str, role_label: str):
    if not question or len(question.strip()) < 3:
        return "Savolingizni yozing.", ""
    hits = search(question, 3, ROLE.get(role_label))
    if not hits:
        return extractive_answer(question, hits), ""
    short = llm_answer(question, hits)
    footer = f"\n\n*{DISCLAIMER}*  \n*Qonunlar holati: {AS_OF}*"
    if short:
        answer = f"### Qisqacha javob\n{short}{footer}"
        sources = "#### Javob qaysi moddalarga asoslangan\n\n" + sources_markdown(question, hits)
    else:
        answer = extractive_answer(question, hits) + footer
        sources = ""
    return answer, sources


with gr.Blocks(title="Huquqiy Yordamchi") as demo:
    gr.Markdown("# Huquqiy Yordamchi\nMehnat va tadbirkorlik bo'yicha savolingizni oddiy tilda yozing. "
                "Javob O'zbekiston qonunlarining aniq moddalariga tayanadi.")
    role = gr.Radio(list(ROLE), value="Men xodimman", label="Kimsiz?")
    q = gr.Textbox(lines=2, label="Savol", placeholder="Masalan: Meni ogohlantirmasdan ishdan bo'shatishsa nima qilaman?")
    btn = gr.Button("Javob olish", variant="primary")
    out = gr.Markdown()
    src = gr.Markdown(label="Manbalar")
    gr.Examples([[e, r] for r, ex in EXAMPLES.items() for e in ex], inputs=[q, role])
    btn.click(demo_fn, [q, role], [out, src])
    q.submit(demo_fn, [q, role], [out, src])

app = gr.mount_gradio_app(app, demo, path="/demo")


@app.get("/", include_in_schema=False)
def root():
    # Hugging Face Spaces opens "/", so send visitors straight to the demo (API docs: /docs)
    return RedirectResponse(url="/demo/")
