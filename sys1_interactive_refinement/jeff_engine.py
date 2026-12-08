"""True System-1 Decision Engine for `jgeuter/Jeff-1.0-Medium` (Gemma 4 12B, bf16) + Shared-Prefix KV Reuse.

Ground-truth compliance with `https://github.com/j-geuter/Jeff` (v1.1.1):
  - Renders exact SemIf JSON prompt (`{"evidence": ..., "criterion": ..., "options": ...}`) with thinking disabled.
  - Loads exact `head.safetensors` (`DecisionHead`: `z = c * tanh(W_0 h / c) + A std(h) + b`, `c = 30.0` for Gemma 4).
  - Applies exact `serving_rule.json` per-type temperatures (`noul_t = 1.1345`, `score_t = 1.1345`, `choice_t = 1.1912`)
    with `commit=False` so continuous calibrated System-1 probabilities in `(0, 1)` are preserved without snapping
    `[0.2, 0.8]` to `{0.199, 0.801}`.
  - Shared-prefix KV-cache reuse: because `"evidence"` comes FIRST in Jeff's SemIf JSON payload, all M questions on
    document d share the exact longest common token prefix `ids[:L_pref]`. One prefill pass computes `past_key_values`
    on `[1, L_pref]`, followed by `batch_repeat_interleave(B)` over right-padded question suffixes `[B, L_suf_max]`.
  - Sharded CLI (`python -m sys1_interactive_refinement.jeff_engine --pool ... --split ... --shard k --num-shards K`)
    acquires `/tmp/archivist_gpu.lock`, writes atomic `.npz` shard checkpoints, and exits so VRAM returns to 0 MiB.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .paths import CACHE_DIR, CODE_DIR, STAGE_DIR, ensure_dirs, gpu_lock, hf_lock
from .prepare_data import load_docs
from .tasks import POOLS

VENDOR_JEFF_SRC = str(CODE_DIR / "vendor" / "jeff_v1_1_1" / "src")
if VENDOR_JEFF_SRC not in sys.path:
    sys.path.insert(0, VENDOR_JEFF_SRC)

JEFF_REPO = "jgeuter/Jeff-1.0-Medium"
JEFF_REV = "1fcdb4d648eec28c4f95f2a1cf2fd0e456a556cb"
SENTINEL = "__JEFF_EVIDENCE_SENTINEL_9f8a7b6c__"


def calibrated_log_odds_from_item_probs(
    noul_probs: np.ndarray,
    score_expected: np.ndarray,
    item_types: list[str],
    eps: float = 1e-5,
) -> np.ndarray:
    """Convert calibrated Jeff item outputs on N docs into an [N, M] calibrated log-odds feature matrix.

    - For `noul` item j: p_j(d) = P_Jeff(yes | d, q_j) -> log(p / (1 - p)).
    - For `score` item j with K levels 0..K-1: expected normalized rubric score
      s_bar_j(d) = sum_{c=0}^{K-1} c * P_Jeff(level=c | d, q_j) / (K - 1) in (0, 1) -> log(s_bar / (1 - s_bar)).
    """
    N = len(noul_probs)
    M = len(item_types)
    X = np.zeros((N, M), dtype=np.float32)
    for j, qt in enumerate(item_types):
        p = noul_probs[:, j] if qt == "noul" else score_expected[:, j]
        p_clip = np.clip(p.astype(np.float64), eps, 1.0 - eps)
        X[:, j] = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
    return X


class PrefixCachedJeffScorer:
    """Exact JeffModel wrapper with sentinel-verified prompt compilation and shared-prefix KV caching."""

    def __init__(self, repo: str = JEFF_REPO, revision: str = JEFF_REV, commit: bool = False):
        import torch
        from jeff.model import JeffModel

        with hf_lock():
            from huggingface_hub import snapshot_download
            snapshot_download(repo, revision=revision)

        self.torch = torch
        self.jm = JeffModel(repo, revision=revision, commit=commit)
        self.tok = self.jm.decider.tokenizer
        self.head = self.jm.decider.head
        self.base = self.jm.decider.base
        self.device = self.jm.decider.device
        self.max_tokens = self.jm.decider.max_tokens

    def compile_question_bank(self, items: list[dict]) -> list[dict]:
        """Pre-render question suffix templates once, verified against Jeff's exact `render_prompt`."""
        from jeff.prompting import render_prompt

        sent_json = json.dumps(SENTINEL, ensure_ascii=False)
        compiled = []
        for it in items:
            q_spec = {"type": it["qtype"], "instructions": it["instructions"], "criteria": it["criteria"]}
            row_s = self.jm.row(SENTINEL, q_spec, it["qid"])
            rendered = render_prompt(self.tok, row_s)
            if rendered.count(sent_json) != 1:
                raise RuntimeError(f"Sentinel split failed for {it['qid']}")
            pre, post = rendered.split(sent_json)
            compiled.append({
                "qid": it["qid"],
                "qtype": it["qtype"],
                "q_spec": q_spec,
                "opt_ids": [o["id"] for o in row_s["options"]],
                "n_opts": len(row_s["options"]),
                "pre": pre,
                "post": post,
            })
        return compiled

    def score_single_doc_uncached(self, state, items: list[dict]) -> dict[str, dict]:
        """Reference uncached single-call Jeff evaluation (1 forward pass per question)."""
        q_dict = {
            it["qid"]: {"type": it["qtype"], "instructions": it["instructions"], "criteria": it["criteria"]}
            for it in items
        }
        return self.jm.decide(state, q_dict)

    def score_single_doc_prefix_cached(
        self, state, compiled_bank: list[dict], chunk_q: int = 96
    ) -> tuple[dict[str, dict], dict]:
        """Evaluate all questions on `state` with shared document prefix KV cache."""
        torch = self.torch
        state_json = json.dumps(state, ensure_ascii=False)
        prompts = [c["pre"] + state_json + c["post"] for c in compiled_bank]
        id_lists = self.tok(prompts, add_special_tokens=False)["input_ids"]
        for c, ids in zip(compiled_bank, id_lists):
            if not ids or len(ids) > self.max_tokens:
                raise ValueError(f"Question {c['qid']}: token length {len(ids)} exceeds {self.max_tokens}")

        lcp = 0
        for toks_at_pos in zip(*id_lists):
            if len(set(toks_at_pos)) == 1:
                lcp += 1
            else:
                break
        lcp = min(lcp, min(len(x) for x in id_lists) - 1)

        t0 = time.perf_counter()
        prefix = torch.tensor([id_lists[0][:lcp]], dtype=torch.long, device=self.device)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        answers: dict[str, dict] = {}
        M = len(compiled_bank)

        with torch.inference_mode():
            pkv_base = self.base(input_ids=prefix, use_cache=True, return_dict=True).past_key_values
            n_chunks = math.ceil(M / chunk_q)
            for ci, s in enumerate(range(0, M, chunk_q)):
                sub_bank = compiled_bank[s : s + chunk_q]
                sub_ids = [x[lcp:] for x in id_lists[s : s + chunk_q]]
                B = len(sub_ids)
                lens = [len(x) for x in sub_ids]
                max_l = max(lens)
                suf = torch.full((B, max_l), pad_id, dtype=torch.long, device=self.device)
                for b, x in enumerate(sub_ids):
                    suf[b, : len(x)] = torch.tensor(x, dtype=torch.long, device=self.device)

                pkv = pkv_base if (n_chunks == 1) else copy.deepcopy(pkv_base)
                pkv.batch_repeat_interleave(B)
                suf_out = self.base(input_ids=suf, past_key_values=pkv, use_cache=False, return_dict=True)
                idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=self.device)
                hidden = suf_out.last_hidden_state[torch.arange(B, device=self.device), idx]
                h = hidden.to(torch.bfloat16).float()
                logits_all = self.head(h).cpu()

                for b, c in enumerate(sub_bank):
                    k_opt = c["n_opts"]
                    probs = torch.softmax(logits_all[b, :k_opt], dim=-1).tolist()
                    answers[c["qid"]] = self.jm.answer(c["qtype"], c["opt_ids"], probs)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        stats = {
            "lcp_tokens": int(lcp),
            "mean_total_tokens": float(np.mean([len(x) for x in id_lists])),
            "forward_seconds": float(elapsed),
        }
        return answers, stats


def score_shard(pool_id: str, split: str, shard_idx: int, num_shards: int) -> Path:
    ensure_dirs()
    out_dir = CACHE_DIR / "jeff" / pool_id
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"{split}_shard{shard_idx:02d}_of_{num_shards:02d}.npz"
    if shard_path.exists():
        print(f"[jeff_engine] Shard already exists: {shard_path}")
        return shard_path

    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())
    items = banks["pools"][pool_id]["items"]
    doc_ids, texts = load_docs(pool_id, split)
    N = len(texts)
    bounds = np.linspace(0, N, num_shards + 1, dtype=int)
    lo, hi = int(bounds[shard_idx]), int(bounds[shard_idx + 1])
    sub_ids = doc_ids[lo:hi]
    sub_texts = texts[lo:hi]
    M = len(items)

    with gpu_lock():
        t_load0 = time.perf_counter()
        scorer = PrefixCachedJeffScorer(JEFF_REPO, JEFF_REV, commit=False)
        load_sec = time.perf_counter() - t_load0
        compiled = scorer.compile_question_bank(items)

        # Warmup once
        if sub_texts:
            _ = scorer.score_single_doc_prefix_cached(sub_texts[0], compiled)

        noul_probs = np.zeros((len(sub_texts), M), dtype=np.float32)
        score_expected = np.zeros((len(sub_texts), M), dtype=np.float32)
        score_probs4 = np.zeros((len(sub_texts), M, 4), dtype=np.float32)
        doc_seconds = np.zeros(len(sub_texts), dtype=np.float32)
        lcp_tokens = np.zeros(len(sub_texts), dtype=np.int32)

        t_run0 = time.perf_counter()
        for di, raw_txt in enumerate(sub_texts):
            txt = raw_txt[:4000] if len(raw_txt) > 4000 else raw_txt
            ans, st = scorer.score_single_doc_prefix_cached(txt, compiled)
            doc_seconds[di] = st["forward_seconds"]
            lcp_tokens[di] = st["lcp_tokens"]
            for qi, it in enumerate(items):
                a = ans[it["qid"]]
                if it["qtype"] == "noul":
                    noul_probs[di, qi] = float(a["noul"])
                else:
                    ps = [float(a["probabilities"][str(lv)]) for lv in range(len(it["criteria"]))]
                    K = len(ps)
                    for lv in range(min(4, K)):
                        score_probs4[di, qi, lv] = ps[lv]
                    score_expected[di, qi] = sum(lv * ps[lv] for lv in range(K)) / max(1, K - 1)
            if (di + 1) % 50 == 0 or (di + 1) == len(sub_texts):
                elapsed = time.perf_counter() - t_run0
                print(
                    f"[jeff_engine] {pool_id}/{split} shard {shard_idx+1}/{num_shards}: "
                    f"{di+1}/{len(sub_texts)} docs ({elapsed:.1f}s, {(di+1)/max(elapsed,1e-6):.2f} docs/s)",
                    flush=True,
                )

        total_forward_sec = time.perf_counter() - t_run0
        del scorer
        import torch
        torch.cuda.empty_cache()

    item_types = [it["qtype"] for it in items]
    logits = calibrated_log_odds_from_item_probs(noul_probs, score_expected, item_types)

    tmp_path = shard_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        lo=np.int32(lo),
        hi=np.int32(hi),
        doc_ids=np.array(sub_ids),
        noul_probs=noul_probs,
        score_expected=score_expected,
        score_probs4=score_probs4,
        logits=logits,
        doc_seconds=doc_seconds,
        lcp_tokens=lcp_tokens,
        load_seconds=np.float32(load_sec),
        total_forward_seconds=np.float32(total_forward_sec),
    )
    tmp_path.replace(shard_path)
    print(f"[jeff_engine] Saved {shard_path} (forward={total_forward_sec:.1f}s)")
    return shard_path


def merge_pool_split(pool_id: str, split: str, num_shards: int) -> Path:
    out_dir = CACHE_DIR / "jeff" / pool_id
    merged_path = out_dir / f"{split}_merged.npz"
    if merged_path.exists():
        return merged_path
    parts = [
        np.load(out_dir / f"{split}_shard{k:02d}_of_{num_shards:02d}.npz", allow_pickle=False)
        for k in range(num_shards)
    ]
    tmp = merged_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        doc_ids=np.concatenate([p["doc_ids"] for p in parts], axis=0),
        noul_probs=np.concatenate([p["noul_probs"] for p in parts], axis=0),
        score_expected=np.concatenate([p["score_expected"] for p in parts], axis=0),
        score_probs4=np.concatenate([p["score_probs4"] for p in parts], axis=0),
        logits=np.concatenate([p["logits"] for p in parts], axis=0),
        doc_seconds=np.concatenate([p["doc_seconds"] for p in parts], axis=0),
        lcp_tokens=np.concatenate([p["lcp_tokens"] for p in parts], axis=0),
        total_forward_seconds=np.float32(sum(float(p["total_forward_seconds"]) for p in parts)),
    )
    tmp.replace(merged_path)
    print(f"[jeff_engine] Merged {merged_path}")
    return merged_path


def load_jeff_cache(pool_id: str, split: str) -> dict[str, np.ndarray]:
    p = CACHE_DIR / "jeff" / pool_id / f"{split}_merged.npz"
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in d.files}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=list(POOLS.keys()))
    ap.add_argument("--split", required=True, choices=["fit", "dev", "test"])
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--merge-if-complete", action="store_true")
    args = ap.parse_args()

    score_shard(args.pool, args.split, args.shard, args.num_shards)
    if args.merge_if_complete:
        out_dir = CACHE_DIR / "jeff" / args.pool
        if all((out_dir / f"{args.split}_shard{k:02d}_of_{args.num_shards:02d}.npz").exists() for k in range(args.num_shards)):
            merge_pool_split(args.pool, args.split, args.num_shards)


if __name__ == "__main__":
    main()
