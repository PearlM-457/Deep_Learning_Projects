# Huquqiy Yordamchi: Uzbek Labor & Small-Business Law Assistant

Ask a question in plain Uzbek ("Oyligimni kechiktirishsa nima qilaman?") and get the
exact article of Uzbek law that answers it, with a link to lex.uz.

Built for two kinds of users:
- **Xodim** (employee): salary, vacation, dismissal, consumer rights
- **Tadbirkor** (small business owner): hiring, YaTT rules, inspections, seller duties

> Capstone project, Module 6 (Transformers), Najot Ta'lim.
> **Try it:** https://pearlm-457.github.io/Deep_Learning_Projects/Legal-Assistant/docs/

**Not legal advice.** The assistant shows which articles of the law look relevant.
For your specific situation, consult a lawyer.

---

## How it works

```
question ──► embedding model ──► top-3 law articles ──► (optional) LLM explains them in simple Uzbek
                                     │
                                     └── always shown with article number + lex.uz link
```

This is retrieval first, generation second. The search step is what we measure (Top-1 / Top-3
accuracy). It also guarantees that every answer points to a real article the user can check.

## Data

| Law | lex.uz | Who asks |
|---|---|---|
| Mehnat kodeksi (Labor Code, 2022, in force from 30.04.2023) | [-6257288](https://lex.uz/uz/docs/-6257288) | both |
| Tadbirkorlik faoliyati erkinligining kafolatlari to'g'risida | [-31846](https://lex.uz/uz/docs/-31846) | business |
| Iste'molchilarning huquqlarini himoya qilish to'g'risida | [-4704](https://lex.uz/uz/docs/-4704) | both |
| Soliq kodeksi (small-business chapters only) | [-4674902](https://lex.uz/uz/docs/-4674902) | business, *planned* |

Decisions that matter for quality:
- **Only acts that are in force.** lex.uz keeps old acts online. The parser detects
  "kuchini yo'qotgan" (repealed) acts and articles and drops them. Every answer carries an `as_of` date.
- **One article (modda) = one unit.** Long articles are split into ~220-word chunks,
  and each chunk starts with "Law, N-modda. Title" so it keeps its context.
- **Apostrophe normalization.** `oʻ o‘ o' o\`` are unified, otherwise "o'z" and "oʻz" look like different words.
- **Hand-written test set.** `data/questions/test_questions.csv`: real, colloquial questions,
  each labeled with the correct article by hand.

## Results

52 hand-labeled questions (35 employee, 17 business owner; 13 easy, 28 medium, 11 hard),
corpus of 677 articles / 805 chunks from 3 laws (as of 2026-12-07).

| Retriever | Top-1 | Top-3 | Top-5 | MRR@10 |
|---|---|---|---|---|
| **multilingual-e5-base** | 33% | **54%** | **63%** | **0.46** |
| multilingual-e5-small (used by the web demo) | **37%** | 50% | 52% | 0.45 |
| BM25 (keyword baseline) | 19% | 40% | 52% | 0.32 |
| all-MiniLM-L6-v2 (English-only, course model) | 12% | 19% | 25% | 0.16 |
| multilingual-e5-base, Uzbek-trimmed vocabulary | 4% | 10% | 10% | 0.07 |

Takeaways:
- Multilingual embeddings beat keyword search clearly (Top-3 54% vs 40%), and the English-only course model
  is far worse than both: model choice matters more than anything else for Uzbek.
- e5-small is almost as good as e5-base at a third of the size, so the browser demo uses it.
- Business-owner questions are easier (Top-3 65%) than employee questions (49%): employees use more
  everyday words ("oylik", "dekret", "haydashdi").
- The Uzbek-trimmed model scored far below its parent model. That points to a setup problem
  (tokenizer or pooling mismatch) rather than a real quality difference; not investigated yet.
- Fine-tuning on article titles was attempted but not finished within the GPU budget.

Why keyword search fails: people say *"oylik"*, the law says *"ish haqi"*; people say *"dekret"*, the law says
*"homiladorlik va tug'ish ta'tili"*. Uzbek suffixes (*oylik-ni*, *kechiktir-sa*) also break exact word matching.
Embedding models compare meaning instead of words.

## Project structure

```
configs/sources.yaml        which laws to include (lex.uz ids)
uzlaw/                      library code
  lexuz.py                  download + parse lex.uz pages into articles
  chunking.py               articles -> retrieval chunks
  retrieval.py              BM25 and embedding retrievers (article-level ranking)
  metrics.py                Top-k accuracy, MRR
  text.py                   Uzbek text normalization
scripts/
  01_scrape.py              step 1: download laws -> data/raw/
  02_build_corpus.py        step 2: parse -> data/processed/{articles,chunks}.jsonl
  find_article.py           helper for labeling test questions
  03_eval_retrieval.py      step 3: compare models -> results/
data/questions/             hand-labeled test questions
tests/                      unit tests (pytest)
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                         # parser + metrics tests

python scripts/01_scrape.py                 # download laws from lex.uz
python scripts/02_build_corpus.py           # build the corpus
python scripts/find_article.py "oylik kechiktirilsa"   # helps you label questions
python scripts/03_eval_retrieval.py --models bm25   # keyword baseline, runs anywhere
```

Embedding models, fine-tuning and the search index run in Colab: open
`notebooks/colab_train_eval.ipynb`, upload the project zip, choose a T4 GPU and press Run all.
It returns `colab_outputs.zip` with `results/` and `index/`.

If lex.uz blocks the download script, open the act in a browser, save it with Ctrl+S
as `data/raw/<slug>.html`, and run step 2.

## Writing test questions (the most important part)

- Write how a normal person asks, not in the law's words: "ishdan haydashsa", not "mehnat shartnomasini bekor qilish".
- Mix easy and hard questions. Include some that need two articles: `gold_articles = "161;162"`.
- Include both audiences (`xodim` / `tadbirkor`).
- Never train on the test questions. Fine-tuning uses pairs generated from the law text itself.

## API and demo

```bash
python scripts/04_build_index.py --model intfloat/multilingual-e5-base   # precompute embeddings
uvicorn app:app --port 8000
```
- `GET  /health`: status, model, number of chunks, law date
- `POST /search` `{"question": "...", "k": 3, "role": "xodim"}`: top articles with scores and links
- `POST /ask`: answer + sources + disclaimer. With `LLM_API_KEY` set, an LLM explains the articles
  in simple Uzbek using only those articles. Without it, the best paragraph of each article is shown.
- `/demo`: Gradio web page with an employee / business-owner toggle

## Live demo (GitHub Pages, free)

**Live demo:** https://pearlm-457.github.io/Deep_Learning_Projects/Legal-Assistant/docs/

`docs/` is a static website: the article embeddings are precomputed, and the visitor's browser embeds the
question with the ONNX version of the same model (Transformers.js). No server, no hosting cost.
```bash
python scripts/07_export_web.py --model intfloat/multilingual-e5-small   # writes docs/data/
```
Then enable GitHub Pages: repository Settings → Pages → Deploy from a branch → `main` / `(root)`.
The site is served from `<repo>/Legal-Assistant/docs/` (all paths in the page are relative, so it works from any folder).

The FastAPI + Gradio version (`app.py`, `Dockerfile`, `scripts/06_deploy_space.py`) runs locally or on any
Docker host. Hugging Face now requires PRO for Docker/Gradio Spaces on free CPU, so the public demo is the
static site.

## Status

- [x] lex.uz scraper and parser (repealed acts and articles filtered), tests
- [x] retrieval (BM25 + embedding models), evaluation script
- [x] FastAPI + Gradio app, Dockerfile for Hugging Face Spaces
- [x] corpus downloaded and built (677 articles, amendment notes removed)
- [x] 52 test questions labeled, BM25 baseline measured
- [x] embedding model comparison (Colab T4); fine-tuning script ready, run not finished
- [x] static web demo (docs/), keyword mode works without a model
- [x] semantic web demo (multilingual-e5-small in the browser)
- [x] published on GitHub Pages
