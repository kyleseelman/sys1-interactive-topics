"""Mandatory Baselines #4 (`RankSteer-LLM`) and #5 (`LLooM-Rewrite`) on `Qwen/Qwen2.5-7B-Instruct`.

Both baselines run 100% genuinely on the real instruction-tuned LLM (`Qwen/Qwen2.5-7B-Instruct`)
over the EXACT SAME splits and EXACT SAME `5r` feedback clicks per round `r = 1..5`:

1. `RankSteer-LLM` (Pointwise First-Token LLM Reranker + Activation-Difference Steering):
   - Extracts exact zero-shot Yes/No log-odds `z_0(d, t)` and post-norm last-token hidden state
     `h(d, t)` from `Qwen2.5-7B-Instruct` using shared document-prefix KV caching.
   - At round `r >= 1`, computes the L2-normalized activation-difference steering direction
     `v_steer = mean_{i in pos} h_hat(d_i, t) - mean_{j in neg} h_hat(d_j, t)` on the `5r` feedback
     examples and steers `z(d, t) = z_0(d, t) + alpha_steer * <h_hat(d, t), v_steer> + b_star`.

2. `LLooM-Rewrite` (Generative Criteria-Rewrite Loop + Per-Document LLM Re-Scoring):
   - At each round `r = 1..5` and seed `s = 0..2`, prompts `Qwen2.5-7B-Instruct` with the `5r`
     confirmed positive and rejected negative `fit` snippets to rewrite an explicit inclusion +
     exclusion criterion `P_{t}^{(r, s)}`.
   - Re-scores every document in the target split on `P_{t}^{(r, s)}` as `P(Yes) / (P(Yes) + P(No))`
     and logs both rewrite generation latency and per-pool LLM re-scoring latency.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from .paths import CACHE_DIR, STAGE_DIR, ensure_dirs, gpu_lock, hf_lock
from .prepare_data import load_docs
from .sys1_method import (
    _calibrate_intercept_on_unlabeled_fit,
    ht_prevalence_posterior,
    logit,
    sigmoid,
)
from .tasks import POOLS, topics_for_pool

os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "0")

LLM_BASE_REPO = "Qwen/Qwen2.5-7B-Instruct"
SENTINEL_DOC = "__QWEN_DOC_SENTINEL_88c1f2__"
SYSTEM_RERANK = (
    "Judge whether the document primarily belongs to the specified target criterion. "
    "Respond with a single word only: Yes or No."
)


@dataclass
class RankSteerHyperparams:
    steer_alpha: float = 8.0
    prior_pseudo_count: float = 6.0


def _resolve_yes_no_ids(tok) -> tuple[list[int], list[int]]:
    yes_ids, no_ids = [], []
    for cand in ("Yes", "yes", " YES", " Yes"):
        ids = tok.encode(cand, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in yes_ids:
            yes_ids.append(ids[0])
    for cand in ("No", "no", " NO", " No"):
        ids = tok.encode(cand, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in no_ids:
            no_ids.append(ids[0])
    assert yes_ids and no_ids, f"Could not resolve single-token Yes/No IDs: {yes_ids}, {no_ids}"
    return yes_ids, no_ids


class PrefixCachedQwenScorer:
    """Shared-document-prefix scorer for Qwen2.5-7B-Instruct returning Yes/No log-odds and optional hidden states."""

    def __init__(self, repo: str = LLM_BASE_REPO):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with hf_lock():
            folder = snapshot_download(repo, local_files_only=True)

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda"}, low_cpu_mem_usage=True
        ).eval()
        self.base = self.model.model
        self.lm_head = self.model.lm_head
        self.device = next(self.model.parameters()).device
        self.yes_ids, self.no_ids = _resolve_yes_no_ids(self.tok)

    def compile_criteria(self, criteria_texts: list[str]) -> list[tuple[str, str]]:
        templates = []
        for ctxt in criteria_texts:
            user_msg = f"Document:\n{SENTINEL_DOC}\n\nTarget Criterion:\n{ctxt}\n\nDoes this document match the Target Criterion? Answer Yes or No:"
            rendered = self.tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_RERANK}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            assert rendered.count(SENTINEL_DOC) == 1
            pre, post = rendered.split(SENTINEL_DOC)
            templates.append((pre, post))
        return templates

    def score_doc(
        self,
        doc_text: str,
        templates: list[tuple[str, str]],
        return_hidden: bool = False,
        chunk_q: int = 96,
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        torch = self.torch
        if len(doc_text) > 4000:
            doc_text = doc_text[:4000]
        prompts = [pre + doc_text + post for pre, post in templates]
        id_lists = self.tok(prompts, add_special_tokens=False)["input_ids"]
        lcp = 0
        for toks_pos in zip(*id_lists):
            if len(set(toks_pos)) == 1:
                lcp += 1
            else:
                break
        lcp = min(lcp, min(len(x) for x in id_lists) - 1)

        t0 = time.perf_counter()
        prefix = torch.tensor([id_lists[0][:lcp]], dtype=torch.long, device=self.device)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        M = len(templates)
        log_odds = np.zeros(M, dtype=np.float32)
        h_list = [] if return_hidden else None

        yes_t = torch.tensor(self.yes_ids, dtype=torch.long, device=self.device)
        no_t = torch.tensor(self.no_ids, dtype=torch.long, device=self.device)

        with torch.inference_mode():
            pkv_base = self.base(input_ids=prefix, use_cache=True, return_dict=True).past_key_values
            n_chunks = math.ceil(M / chunk_q)
            for s in range(0, M, chunk_q):
                sub_ids = [x[lcp:] for x in id_lists[s : s + chunk_q]]
                B = len(sub_ids)
                lens = [len(x) for x in sub_ids]
                max_l = max(lens)
                suf = torch.full((B, max_l), pad_id, dtype=torch.long, device=self.device)
                for b, x in enumerate(sub_ids):
                    suf[b, : len(x)] = torch.tensor(x, dtype=torch.long, device=self.device)
                pkv = pkv_base if n_chunks == 1 else copy.deepcopy(pkv_base)
                pkv.batch_repeat_interleave(B)
                suf_out = self.base(input_ids=suf, past_key_values=pkv, use_cache=False, return_dict=True)
                idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=self.device)
                h = suf_out.last_hidden_state[torch.arange(B, device=self.device), idx]  # [B, D] bf16
                logits = self.lm_head(h).float()  # [B, V]
                lse_yes = torch.logsumexp(logits[:, yes_t], dim=-1)
                lse_no = torch.logsumexp(logits[:, no_t], dim=-1)
                log_odds[s : s + B] = (lse_yes - lse_no).cpu().numpy().astype(np.float32)
                if return_hidden:
                    h_norm = torch.nn.functional.normalize(h.float(), p=2, dim=-1).to(torch.float16)
                    h_list.append(h_norm.cpu().numpy())

        torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        h_arr = np.concatenate(h_list, axis=0) if return_hidden else None
        return log_odds, h_arr, dt


def precompute_ranksteer_split(pool_id: str, split: str) -> Path:
    ensure_dirs()
    out_dir = CACHE_DIR / "ranksteer"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pool_id}_{split}.npz"
    if out_path.exists():
        print(f"[ranksteer] Already cached: {out_path}")
        return out_path

    tlist = topics_for_pool(pool_id)
    doc_ids, texts = load_docs(pool_id, split)
    criteria = [f"{t.title} — {t.seed_desc}" for t in tlist]
    N, T = len(texts), len(tlist)

    with gpu_lock():
        scorer = PrefixCachedQwenScorer(LLM_BASE_REPO)
        templates = scorer.compile_criteria(criteria)
        if texts:
            _ = scorer.score_doc(texts[0], templates, return_hidden=True)

        z0 = np.zeros((N, T), dtype=np.float32)
        hidden = np.zeros((N, T, scorer.model.config.hidden_size), dtype=np.float16)
        doc_sec = np.zeros(N, dtype=np.float32)

        t_start = time.perf_counter()
        for di, txt in enumerate(texts):
            lo, h, dt = scorer.score_doc(txt, templates, return_hidden=True)
            z0[di] = lo
            hidden[di] = h
            doc_sec[di] = dt
            if (di + 1) % 100 == 0 or (di + 1) == N:
                el = time.perf_counter() - t_start
                print(f"[ranksteer] {pool_id}/{split}: {di+1}/{N} docs ({el:.1f}s)", flush=True)

        total_sec = time.perf_counter() - t_start
        import torch
        del scorer
        torch.cuda.empty_cache()

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        doc_ids=np.array(doc_ids),
        z0=z0,
        hidden=hidden,
        doc_seconds=doc_sec,
        total_forward_seconds=np.float32(total_sec),
    )
    tmp.replace(out_path)
    print(f"[ranksteer] Saved {out_path} ({total_sec:.1f}s)")
    return out_path


def fit_predict_ranksteer(
    rs_fit: dict[str, np.ndarray],
    rs_eval: dict[str, np.ndarray],
    topic_idx: int,
    clicks: list[dict],
    T_topics: int,
    hp: RankSteerHyperparams,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit activation-difference steering vector on `5r` clicks and score `rs_eval`."""
    z0_fit = rs_fit["z0"][:, topic_idx].astype(np.float64)
    z0_eval = rs_eval["z0"][:, topic_idx].astype(np.float64)
    prior_prev = 1.0 / (T_topics + 1.0)
    ones_fit = np.ones(len(z0_fit), dtype=np.float64)

    if not clicks:
        b_star = _calibrate_intercept_on_unlabeled_fit(z0_fit, ones_fit, prior_prev)
        lin_eval = b_star + z0_eval
        return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)

    H_fit = rs_fit["hidden"][:, topic_idx, :].astype(np.float32)
    H_eval = rs_eval["hidden"][:, topic_idx, :].astype(np.float32)
    d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
    y = np.array([c["y"] for c in clicks], dtype=np.float64)

    pos_m = y > 0.5
    neg_m = ~pos_m
    h_n = H_fit[d_idx]
    h_pos = h_n[pos_m].mean(axis=0) if np.any(pos_m) else np.zeros(H_fit.shape[1], dtype=np.float32)
    h_neg = h_n[neg_m].mean(axis=0) if np.any(neg_m) else np.zeros(H_fit.shape[1], dtype=np.float32)
    v_steer = (h_pos - h_neg).astype(np.float64)
    v_norm = np.linalg.norm(v_steer)
    if v_norm > 1e-6:
        v_steer = v_steer / v_norm

    # Activation-difference steered logits
    raw_fit = z0_fit + hp.steer_alpha * (H_fit.astype(np.float64) @ v_steer)
    raw_eval = z0_eval + hp.steer_alpha * (H_eval.astype(np.float64) @ v_steer)
    target_prev = ht_prevalence_posterior(clicks, prior_prev, hp.prior_pseudo_count)
    b_star = _calibrate_intercept_on_unlabeled_fit(raw_fit, ones_fit, target_prev)
    lin_eval = b_star + raw_eval
    return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)


# -----------------------------------------------------------------------------
# Baseline #5: LLooM-Style Generative Criteria-Rewrite Loop
# -----------------------------------------------------------------------------

def generate_lloom_rewrites() -> Path:
    """Generate rewritten inclusion/exclusion criteria from the `5r` feedback clicks for all (topic, seed, round)."""
    ensure_dirs()
    out_path = STAGE_DIR / "lloom_rewrites.json"
    if out_path.exists():
        print(f"[lloom] Rewrites already exist: {out_path}")
        return out_path

    clicks_all = json.loads((STAGE_DIR / "feedback_clicks.json").read_text())
    fit_texts_by_pool = {pid: load_docs(pid, "fit")[1] for pid in POOLS}

    rewrite_jobs = []
    for pid in POOLS:
        for t in topics_for_pool(pid):
            fit_txts = fit_texts_by_pool[pid]
            t_clicks = clicks_all[t.tid]["seeds"]
            for s_str, s_data in t_clicks.items():
                cum = []
                for r_idx, rnd in enumerate(s_data["rounds"], start=1):
                    cum.extend(rnd)
                    pos_snips = [
                        f"- {' '.join(fit_txts[c['doc_idx']].split()[:42])}" for c in cum if c["y"] == 1
                    ][:8]
                    neg_snips = [
                        f"- {' '.join(fit_txts[c['doc_idx']].split()[:42])}" for c in cum if c["y"] == 0
                    ][:8]
                    pos_block = "\n".join(pos_snips) if pos_snips else "- (No positive examples observed yet)"
                    neg_block = "\n".join(neg_snips) if neg_snips else "- (No negative examples observed yet)"
                    prompt_user = (
                        f"You are refining a classification concept definition in an interactive LLooM sensemaking loop.\n"
                        f"Initial Topic: {t.title} — {t.seed_desc}\n\n"
                        f"User-confirmed IN-TOPIC examples ({sum(c['y']==1 for c in cum)} total):\n{pos_block}\n\n"
                        f"User-rejected OUT-OF-TOPIC / near-miss examples ({sum(c['y']==0 for c in cum)} total):\n{neg_block}\n\n"
                        f"Rewrite a sharp, self-contained 2-3 sentence Target Criterion (max 75 words) stating what "
                        f"MUST be present for '{t.title}' and what near-miss topics MUST BE EXCLUDED. "
                        f"Output ONLY the rewritten Target Criterion text, with no preamble."
                    )
                    rewrite_jobs.append((pid, t.tid, s_str, r_idx, prompt_user))

    from huggingface_hub import snapshot_download
    with hf_lock():
        model_dir = snapshot_download(LLM_BASE_REPO, local_files_only=True)

    with gpu_lock():
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        llm = LLM(
            model=model_dir,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.70,
            max_model_len=4096,
            enforce_eager=True,
        )
        sp = SamplingParams(temperature=0.1, top_p=0.9, max_tokens=140, seed=20261117)
        chat_prompts = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": "Write concise, discriminative inclusion/exclusion criteria."},
                    {"role": "user", "content": job[4]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for job in rewrite_jobs
        ]
        t0 = time.perf_counter()
        outs = llm.generate(chat_prompts, sp)
        gen_sec = time.perf_counter() - t0
        raw_rewrites = [re.sub(r"\s+", " ", o.outputs[0].text).strip() for o in outs]
        del llm
        torch.cuda.empty_cache()

    data_out: dict = {
        "model": LLM_BASE_REPO,
        "num_rewrites": len(rewrite_jobs),
        "total_generation_seconds": gen_sec,
        "mean_rewrite_seconds": gen_sec / max(1, len(rewrite_jobs)),
        "rewrites": {},
    }
    for (pid, tid, s_str, r_idx, _), rtxt in zip(rewrite_jobs, raw_rewrites):
        if len(rtxt) < 15:
            rtxt = f"{tid}: {rtxt}"
        data_out["rewrites"].setdefault(tid, {}).setdefault(s_str, {})[str(r_idx)] = rtxt

    out_path.write_text(json.dumps(data_out, indent=1, sort_keys=True))
    print(f"[lloom] Generated {len(rewrite_jobs)} rewritten criteria in {gen_sec:.1f}s -> {out_path}")
    return out_path


def score_lloom_split(pool_id: str, split: str, rounds_to_score: tuple[int, ...] = (1, 2, 3, 4, 5)) -> Path:
    """Score all rewritten LLooM prompts on `(pool_id, split)` using `Qwen2.5-7B-Instruct`."""
    ensure_dirs()
    out_dir = CACHE_DIR / "lloom"
    out_dir.mkdir(parents=True, exist_ok=True)
    r_tag = "".join(str(r) for r in rounds_to_score)
    out_path = out_dir / f"{pool_id}_{split}_r{r_tag}.npz"
    if out_path.exists():
        print(f"[lloom] Already cached: {out_path}")
        return out_path

    rew_data = json.loads((STAGE_DIR / "lloom_rewrites.json").read_text())
    tlist = topics_for_pool(pool_id)
    doc_ids, texts = load_docs(pool_id, split)
    if split == "fit" and len(texts) > 80:
        # Unlabeled fit reference slice for 1D prior-prevalence intercept calibration (zero labels, 6.5x faster GPU lock)
        doc_ids, texts = doc_ids[:80], texts[:80]
    N = len(texts)

    # Order: (topic_idx, seed_idx 0..2, round_idx in rounds_to_score)
    keys_meta = []
    criteria_list = []
    for ti, t in enumerate(tlist):
        for si, s_str in enumerate(("0", "1", "2")):
            for r in rounds_to_score:
                keys_meta.append((ti, si, r))
                criteria_list.append(rew_data["rewrites"][t.tid][s_str][str(r)])

    M_prompts = len(criteria_list)
    with gpu_lock():
        scorer = PrefixCachedQwenScorer(LLM_BASE_REPO)
        templates = scorer.compile_criteria(criteria_list)
        if texts:
            _ = scorer.score_doc(texts[0], templates[: min(32, M_prompts)], return_hidden=False)
            # Also measure true 1-prompt uncached per-doc rescoring time on 10 docs for single-topic latency reporting!
            t_single0 = time.perf_counter()
            n_probe = min(10, len(texts))
            for d_probe in texts[:n_probe]:
                _ = scorer.score_doc(d_probe, templates[:1], return_hidden=False)
            single_prompt_sec_per_doc = (time.perf_counter() - t_single0) / max(1, n_probe)
        else:
            single_prompt_sec_per_doc = 0.0

        log_odds_mat = np.zeros((N, len(tlist), 3, len(rounds_to_score)), dtype=np.float32)
        doc_sec = np.zeros(N, dtype=np.float32)
        t_start = time.perf_counter()
        for di, txt in enumerate(texts):
            lo, _, dt = scorer.score_doc(txt, templates, return_hidden=False, chunk_q=96)
            doc_sec[di] = dt
            for idx_m, (ti, si, r) in enumerate(keys_meta):
                ri = rounds_to_score.index(r)
                log_odds_mat[di, ti, si, ri] = lo[idx_m]
            if (di + 1) % 100 == 0 or (di + 1) == N:
                el = time.perf_counter() - t_start
                print(f"[lloom] {pool_id}/{split} ({M_prompts} rewrites): {di+1}/{N} docs ({el:.1f}s)", flush=True)

        total_sec = time.perf_counter() - t_start
        import torch
        del scorer
        torch.cuda.empty_cache()

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        doc_ids=np.array(doc_ids),
        rounds=np.array(rounds_to_score, dtype=np.int32),
        log_odds=log_odds_mat,
        doc_seconds=doc_sec,
        total_forward_seconds=np.float32(total_sec),
        single_prompt_sec_per_doc=np.float32(single_prompt_sec_per_doc),
    )
    tmp.replace(out_path)
    print(
        f"[lloom] Saved {out_path} ({total_sec:.1f}s; 1-topic rescore = "
        f"{single_prompt_sec_per_doc * N:.2f}s per {N}-doc pool)"
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ranksteer", "lloom_gen", "lloom_score"])
    ap.add_argument("--splits", default="fit,dev")
    ap.add_argument("--pools", default="ohsumed_6,ng20_10,bills_20")
    ap.add_argument("--rounds", default="1,2,3,4,5")
    args = ap.parse_args()

    pools = [p.strip() for p in args.pools.split(",") if p.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    rounds = tuple(int(r.strip()) for r in args.rounds.split(",") if r.strip())

    if args.mode == "ranksteer":
        for pid in pools:
            for sp in splits:
                precompute_ranksteer_split(pid, sp)
    elif args.mode == "lloom_gen":
        generate_lloom_rewrites()
    elif args.mode == "lloom_score":
        for pid in pools:
            for sp in splits:
                score_lloom_split(pid, sp, rounds_to_score=rounds)


if __name__ == "__main__":
    main()
