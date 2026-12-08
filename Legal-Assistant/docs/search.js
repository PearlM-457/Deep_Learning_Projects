// Pure search logic (no DOM): text normalization, BM25, vector search, article ranking.
// Mirrors uzlaw/text.py and uzlaw/retrieval.py so the browser ranks like the Python evaluation.

const APOS = /[ʻʼ‘’`´]/g;

export function normalize(text) {
  return text.normalize("NFKC").replace(APOS, "'").replace(/\s+/g, " ").trim();
}

export function tokenize(text) {
  return (normalize(text).toLowerCase().match(/[a-z0-9']+/g) || [])
    .map((t) => t.replace(/^'+|'+$/g, ""))
    .filter(Boolean);
}

// BM25 Okapi (k1=1.5, b=0.75, same defaults as rank_bm25)
export class BM25 {
  constructor(docs, k1 = 1.5, b = 0.75) {
    this.k1 = k1; this.b = b;
    this.tf = docs.map((d) => {
      const m = new Map();
      for (const t of tokenize(d)) m.set(t, (m.get(t) || 0) + 1);
      return m;
    });
    this.len = this.tf.map((m) => [...m.values()].reduce((a, c) => a + c, 0));
    this.avg = this.len.reduce((a, c) => a + c, 0) / Math.max(1, docs.length);
    const df = new Map();
    for (const m of this.tf) for (const t of m.keys()) df.set(t, (df.get(t) || 0) + 1);
    const n = docs.length;
    this.idf = new Map();
    let sum = 0;
    for (const [t, f] of df) { const v = Math.log((n - f + 0.5) / (f + 0.5)); this.idf.set(t, v); sum += v; }
    const eps = 0.25 * (sum / Math.max(1, df.size));
    for (const [t, v] of this.idf) if (v < 0) this.idf.set(t, eps);
  }
  scores(query) {
    const q = tokenize(query);
    return this.tf.map((m, i) => {
      let s = 0;
      for (const t of q) {
        const f = m.get(t);
        if (!f) continue;
        s += this.idf.get(t) * (f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + this.b * this.len[i] / this.avg));
      }
      return s;
    });
  }
}

// cosine similarity = dot product, because all vectors are L2-normalized
export function dotScores(emb, dim, q) {
  const n = emb.length / dim;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const o = i * dim;
    for (let j = 0; j < dim; j++) s += emb[o + j] * q[j];
    out[i] = s;
  }
  return out;
}

// best chunk per article decides the article's rank
export function rankArticles(chunks, scores, k = 3, allowedLaws = null) {
  const order = [...scores.keys()].sort((a, b) => scores[b] - scores[a]);
  const seen = new Set();
  const out = [];
  for (const i of order) {
    const c = chunks[i];
    if (allowedLaws && !allowedLaws.has(c.law)) continue;
    const key = `${c.law}:${c.no}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ ...c, key, score: scores[i] });
    if (out.length >= k) break;
  }
  return out;
}

// paragraph sharing the most words with the question (shown highlighted)
export function bestParagraph(question, text) {
  const q = new Set(tokenize(question));
  const paras = text.split("\n").slice(1).filter((p) => p.trim());
  if (!paras.length) return { index: -1, paras };
  let best = 0, bestScore = -1;
  paras.forEach((p, i) => {
    const s = tokenize(p).filter((t) => q.has(t)).length;
    if (s > bestScore) { best = i; bestScore = s; }
  });
  return { index: best, paras };
}
