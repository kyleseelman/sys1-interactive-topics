"""Precompute BAAI/bge-large-en-v1.5 embeddings and fit-only Okapi BM25 + TF-IDF features.

Strictly zero-leakage:
  - Dense embeddings are computed document-independently with BAAI/bge-large-en-v1.5 (1024-d, L2-normalized).
  - BM25 IDF and TF-IDF vocabulary are fit EXCLUSIVELY on the unlabeled `fit` split of each pool.
  - Exits immediately after saving `.npz` caches so GPU VRAM returns to 0 MiB.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter

import numpy as np

from .paths import CACHE_DIR, ensure_dirs, gpu_lock, hf_lock
from .prepare_data import load_docs
from .tasks import POOLS, topics_for_pool

BGE_MODEL = "BAAI/bge-large-en-v1.5"
BGE_REV = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-]{1,}")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has", "had",
    "not", "but", "what", "all", "can", "when", "who", "will", "more", "about", "into", "than", "them",
    "its", "out", "other", "also", "some", "could", "would", "should", "their", "there", "been", "which",
    "such", "may", "under", "act", "section", "title", "bill", "summary", "discussions", "concerning",
    "studies", "clinical", "primarily", "focused", "legislation",
}


def tokenize_bm25(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


class OkapiBM25FitOnly:
    """Okapi BM25 + TF-IDF lexical vectorizer fit strictly on `fit` documents."""

    def __init__(self, fit_texts: list[str], k1: float = 1.5, b: float = 0.75, max_vocab: int = 4000):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize_bm25(t) for t in fit_texts]
        self.N = len(self.doc_tokens)
        self.avgdl = max(1.0, sum(len(x) for x in self.doc_tokens) / max(1, self.N))

        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            for w in set(toks):
                df[w] += 1
        self.idf: dict[str, float] = {}
        for w, freq in df.items():
            self.idf[w] = math.log(1.0 + (self.N - freq + 0.5) / (freq + 0.5))

        # Top vocabulary by fit DF (excluding ultra-rare DF < 2) for dense lexical probe features
        kept = [(w, freq) for w, freq in df.items() if freq >= 2]
        kept.sort(key=lambda x: (-x[1], x[0]))
        self.vocab = [w for w, _ in kept[:max_vocab]]
        self.w2i = {w: i for i, w in enumerate(self.vocab)}

    def score_query_on_texts(self, query_text: str, texts: list[str]) -> np.ndarray:
        q_toks = tokenize_bm25(query_text)
        if not q_toks:
            return np.zeros(len(texts), dtype=np.float32)
        out = np.zeros(len(texts), dtype=np.float32)
        for i, txt in enumerate(texts):
            dtoks = tokenize_bm25(txt)
            dl = len(dtoks)
            if dl == 0:
                continue
            tf = Counter(dtoks)
            s = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f > 0:
                    idf = self.idf.get(qt, 0.0)
                    s += idf * (f * (self.k1 + 1.0)) / (f + norm)
            out[i] = s
        return out

    def lexical_matrix(self, texts: list[str]) -> np.ndarray:
        """L2-normalized BM25-weighted lexical term matrix [N, V] using fit-only vocab & IDF."""
        X = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, txt in enumerate(texts):
            dtoks = tokenize_bm25(txt)
            dl = len(dtoks)
            if dl == 0:
                continue
            tf = Counter(dtoks)
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for w, f in tf.items():
                j = self.w2i.get(w)
                if j is not None:
                    X[i, j] = self.idf[w] * (f * (self.k1 + 1.0)) / (f + norm)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X /= np.maximum(norms, 1e-8)
        return X


def compute_bge_embeddings(texts_by_key: dict[str, list[str]], batch_size: int = 64) -> dict[str, np.ndarray]:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    with hf_lock():
        folder = snapshot_download(BGE_MODEL, revision=BGE_REV)

    with gpu_lock():
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
        out: dict[str, np.ndarray] = {}
        with torch.inference_mode():
            for key, texts in texts_by_key.items():
                embs = []
                for s in range(0, len(texts), batch_size):
                    batch = texts[s : s + batch_size]
                    enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                    h = model(**enc).last_hidden_state[:, 0]  # CLS pooling per BGE-large-en-v1.5 spec
                    h = torch.nn.functional.normalize(h.float(), p=2, dim=-1)
                    embs.append(h.cpu().numpy().astype(np.float32))
                out[key] = np.concatenate(embs, axis=0)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        del model
        torch.cuda.empty_cache()
        print(f"[embed_bm25] Computed BGE-large embeddings in {elapsed:.2f}s")
    return out


def main() -> None:
    ensure_dirs()
    out_dir = CACHE_DIR / "embed_bm25"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if all((out_dir / f"{pid}.npz").exists() for pid in POOLS) and meta_path.exists():
        print(f"[embed_bm25] All caches exist in {out_dir}")
        return

    texts_to_embed: dict[str, list[str]] = {}
    raw_texts: dict[tuple[str, str], list[str]] = {}
    for pid in POOLS:
        for sp in ("fit", "dev", "test"):
            _, txts = load_docs(pid, sp)
            raw_texts[(pid, sp)] = txts
            texts_to_embed[f"{pid}/{sp}"] = txts
        tlist = topics_for_pool(pid)
        texts_to_embed[f"{pid}/queries"] = [
            f"{BGE_QUERY_PREFIX}{t.title}: {t.seed_desc}" for t in tlist
        ]

    t_gpu0 = time.perf_counter()
    embs = compute_bge_embeddings(texts_to_embed)
    gpu_sec = time.perf_counter() - t_gpu0

    meta = {"bge_model": BGE_MODEL, "bge_revision": BGE_REV, "gpu_embed_seconds": gpu_sec, "pools": {}}
    for pid in POOLS:
        t0 = time.perf_counter()
        tlist = topics_for_pool(pid)
        bm25 = OkapiBM25FitOnly(raw_texts[(pid, "fit")])
        q_texts = [f"{t.title} {t.seed_desc}" for t in tlist]

        arrays: dict[str, np.ndarray] = {
            "query_dense": embs[f"{pid}/queries"],
        }
        for sp in ("fit", "dev", "test"):
            txts = raw_texts[(pid, sp)]
            arrays[f"{sp}_dense"] = embs[f"{pid}/{sp}"]
            arrays[f"{sp}_lex"] = bm25.lexical_matrix(txts)
            q_bm25 = np.stack([bm25.score_query_on_texts(qt, txts) for qt in q_texts], axis=1)  # [N, T]
            arrays[f"{sp}_bm25_q"] = q_bm25

        npz_path = out_dir / f"{pid}.npz"
        tmp_path = out_dir / f"{pid}.tmp.npz"
        np.savez_compressed(tmp_path, **arrays)
        tmp_path.replace(npz_path)
        meta["pools"][pid] = {
            "vocab_size": len(bm25.vocab),
            "bm25_cpu_seconds": time.perf_counter() - t0,
        }
        print(f"[embed_bm25] Saved {npz_path} (vocab={len(bm25.vocab)})")

    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
