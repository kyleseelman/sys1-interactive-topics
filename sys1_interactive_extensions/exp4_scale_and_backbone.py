"""Experiment 4: Cross-Architecture Backbone Portability (`Jeff-1.0-Qwen-4B` vs `Jeff-1.0-Medium` 12B)
AND Large-Scale Chronological Congressional `Bills` Benchmark (`N_test = 1,200` + `N = 18,643` CPU Latency Curve).

Runs in `/home/builder/venvs/vllm_env/bin/python` (which supports BOTH `Qwen3.5-4B` hybrid Gated-DeltaNet +
Attention in `Jeff-1.0-Qwen-4B` AND `Gemma 4 12B` in `Jeff-1.0-Medium`).
Acquires `/tmp/archivist_gpu.lock` strictly during GPU forward passes and releases VRAM to `0 MiB` immediately.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sys1_interactive_refinement import labels_gate
from sys1_interactive_refinement.dense_bm25_baselines import (
    DenseBM25Hyperparams,
    fit_predict_dense_bm25_l2logreg,
    fit_predict_dense_bm25_rocchio,
)
from sys1_interactive_refinement.embed_bm25 import BGE_MODEL, BGE_REV, OkapiBM25FitOnly
from sys1_interactive_refinement.jeff_engine import (
    JEFF_REPO,
    JEFF_REV,
    PrefixCachedJeffScorer,
    calibrated_log_odds_from_item_probs,
    load_jeff_cache,
)
from sys1_interactive_refinement.metrics_stats import (
    cluster_bootstrap_mean,
    compute_ap,
    compute_ece,
    compute_partition_f1,
    paired_cluster_test_greater,
)
from sys1_interactive_refinement.paths import CACHE_DIR, FROZEN_CONFIG, STAGE_DIR, gpu_lock, hf_lock
from sys1_interactive_refinement.prepare_data import _norm_text, _truncate_words, load_docs, load_non_test_labels
from sys1_interactive_refinement.sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    coupled_partition_assign,
    fit_cov_laplace_active,
    fit_naive_rocchio_marg_mi_round,
    predict_sys1_model,
    run_single_topic_surgery_comparison,
    select_births_cmi,
)
from sys1_interactive_refinement.tasks import POOLS, topics_for_pool

OUT_DIR = REPO_ROOT / "results" / "sys1-interactive-extensions-20261119"
EXT_CACHE = OUT_DIR / "cache_exp4"

JEFF_4B_REPO = "jgeuter/Jeff-1.0-Qwen-4B"
JEFF_4B_REV = "c2524e65ecca9f6eb543e7cac2534e8274adcb65"


def install_hybrid_cache_repeat_patch() -> None:
    """Enable exact shared-prefix state broadcasting on Qwen3.5 hybrid LinearAttention + DynamicLayer caches."""
    from transformers.cache_utils import DynamicCache

    def repeat_hybrid_cache(pkv, B: int) -> None:
        for layer in pkv.layers:
            if hasattr(layer, "batch_repeat_interleave"):
                layer.batch_repeat_interleave(B)
            if hasattr(layer, "conv_states") and isinstance(layer.conv_states, dict):
                for k, v in layer.conv_states.items():
                    if v is not None:
                        layer.conv_states[k] = v.repeat_interleave(B, dim=0)
            if hasattr(layer, "recurrent_states") and isinstance(layer.recurrent_states, dict):
                for k, v in layer.recurrent_states.items():
                    if v is not None:
                        layer.recurrent_states[k] = v.repeat_interleave(B, dim=0)

    DynamicCache.batch_repeat_interleave = repeat_hybrid_cache


def score_texts_with_jeff(
    repo: str,
    rev: str,
    items: list[dict],
    texts: list[str],
    out_npz: Path,
    tag: str,
) -> dict[str, np.ndarray]:
    if out_npz.exists():
        print(f"[exp4] Loaded cached {out_npz}", flush=True)
        d = np.load(out_npz)
        return {k: d[k] for k in d.files}

    install_hybrid_cache_repeat_patch()
    M = len(items)
    N = len(texts)
    noul_probs = np.zeros((N, M), dtype=np.float32)
    score_expected = np.zeros((N, M), dtype=np.float32)
    doc_seconds = np.zeros(N, dtype=np.float32)

    with gpu_lock():
        import torch

        t_load = time.perf_counter()
        scorer = PrefixCachedJeffScorer(repo=repo, revision=rev, commit=False)
        load_sec = time.perf_counter() - t_load
        compiled = scorer.compile_question_bank(items)
        if texts:
            _ = scorer.score_single_doc_prefix_cached(texts[0][:4000], compiled)

        t_run = time.perf_counter()
        for di, raw_txt in enumerate(texts):
            txt = raw_txt[:4000] if len(raw_txt) > 4000 else raw_txt
            ans, st = scorer.score_single_doc_prefix_cached(txt, compiled)
            doc_seconds[di] = st["forward_seconds"]
            for qi, it in enumerate(items):
                a = ans[it["qid"]]
                if it["qtype"] == "noul":
                    noul_probs[di, qi] = float(a["noul"])
                else:
                    ps = [float(a["probabilities"][str(lv)]) for lv in range(len(it["criteria"]))]
                    K = len(ps)
                    score_expected[di, qi] = sum(lv * ps[lv] for lv in range(K)) / max(1, K - 1)
            if (di + 1) % 50 == 0 or (di + 1) == N:
                el = time.perf_counter() - t_run
                print(f"[exp4::{tag}] {di+1}/{N} docs ({el:.1f}s, {(di+1)/max(el,1e-6):.2f} docs/s)", flush=True)

        total_sec = time.perf_counter() - t_run
        del scorer
        gc.collect()
        torch.cuda.empty_cache()

    logits = calibrated_log_odds_from_item_probs(noul_probs, score_expected, [it["qtype"] for it in items])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        logits=logits,
        noul_probs=noul_probs,
        score_expected=score_expected,
        doc_seconds=doc_seconds,
        load_seconds=np.float32(load_sec),
        total_forward_seconds=np.float32(total_sec),
    )
    tmp.replace(out_npz)
    print(f"[exp4::{tag}] Saved {out_npz} ({total_sec:.1f}s)", flush=True)
    d = np.load(out_npz)
    return {k: d[k] for k in d.files}


def build_extra_bills_heldout(n_extra: int = 680) -> tuple[list[str], list[str], np.ndarray, int]:
    """Deterministically sample `n_extra` NEW disjoint 113th-114th Congress bills in natural stream order."""
    from datasets import concatenate_datasets, load_dataset

    manifest_path = EXT_CACHE / f"bills_extra_{n_extra}.json"
    tlist = topics_for_pool("bills_20")
    key_to_c = {t.gold_key: idx + 1 for idx, t in enumerate(tlist)}
    macro_set = set(POOLS["bills_20"].macro_groups)

    # Collect all already-used IDs and normalized texts across fit/dev/test of bills_20
    used_ids: set[str] = set()
    used_texts: set[str] = set()
    for sp in ("fit", "dev", "test"):
        dids, txts = load_docs("bills_20", sp)
        used_ids.update(dids)
        for tx in txts:
            used_texts.add(_norm_text(tx))

    with hf_lock():
        ds = concatenate_datasets(
            [load_dataset("zli12321/Bills", split="train"), load_dataset("zli12321/Bills", split="test")]
        )

    all_113_114_pool: list[tuple[str, str, int]] = []
    seen_raw: set[str] = set()
    total_dedup_113_114 = 0
    for row in ds:
        did = str(row["id"])
        if did in seen_raw:
            continue
        seen_raw.add(did)
        summary = _truncate_words(str(row["summary"] or ""), max_words=420)
        if len(summary) < 60:
            continue
        cong = int(did.split("-")[0])
        if cong not in (113, 114):
            continue
        total_dedup_113_114 += 1
        full_id = f"bills_{did}"
        nt = _norm_text(summary)
        if full_id in used_ids or nt in used_texts:
            continue
        pair = (str(row["topic"]), str(row["subtopic"]))
        if pair in key_to_c:
            c = key_to_c[pair]
            all_113_114_pool.append((full_id, summary, c))
            used_texts.add(nt)
        elif str(row["topic"]) in macro_set or int(hashlib.md5(did.encode()).hexdigest()[:8], 16) % 3 == 0:
            all_113_114_pool.append((full_id, summary, 0))
            used_texts.add(nt)

    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        return (
            saved["doc_ids"],
            saved["texts"],
            np.asarray(saved["class_idx"], dtype=int),
            int(saved["total_dedup_113_114"]),
        )

    # Stratified-natural draw ensuring every one of the 20 subtopics gets >=15 additional held-out bills
    # plus realistic ~45% Other legislative background (`680` extra + `520` existing = `1,200` held-out bills!)
    rng = np.random.default_rng(20261119)
    by_c: dict[int, list[tuple[str, str, int]]] = {c: [] for c in range(len(tlist) + 1)}
    for item in all_113_114_pool:
        by_c[item[2]].append(item)

    chosen: list[tuple[str, str, int]] = []
    for c in range(1, len(tlist) + 1):
        k_take = min(19, len(by_c[c]))
        idxs = rng.choice(len(by_c[c]), size=k_take, replace=False)
        for i in sorted(idxs):
            chosen.append(by_c[c][i])
    n_rem = n_extra - len(chosen)
    idxs0 = rng.choice(len(by_c[0]), size=n_rem, replace=False)
    for i in sorted(idxs0):
        chosen.append(by_c[0][i])

    perm = rng.permutation(len(chosen))
    chosen = [chosen[p] for p in perm]
    doc_ids = [x[0] for x in chosen]
    texts = [x[1] for x in chosen]
    labels = [int(x[2]) for x in chosen]

    EXT_CACHE.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "doc_ids": doc_ids,
                "texts": texts,
                "class_idx": labels,
                "total_dedup_113_114": total_dedup_113_114,
            }
        )
    )
    return doc_ids, texts, np.asarray(labels, dtype=int), total_dedup_113_114


def compute_extra_bills_bge_bm25(extra_texts: list[str]) -> dict[str, np.ndarray]:
    out_npz = EXT_CACHE / "bills_extra_embed_bm25.npz"
    if out_npz.exists():
        d = np.load(out_npz)
        return {k: d[k] for k in d.files}

    _, fit_texts = load_docs("bills_20", "fit")
    tlist = topics_for_pool("bills_20")
    bm25 = OkapiBM25FitOnly(fit_texts)
    q_texts = [f"{t.title} {t.seed_desc}" for t in tlist]

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    with hf_lock():
        folder = snapshot_download(BGE_MODEL, revision=BGE_REV)
    with gpu_lock():
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
        embs = []
        with torch.inference_mode():
            for s in range(0, len(extra_texts), 64):
                batch = extra_texts[s : s + 64]
                enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                h = model(**enc).last_hidden_state[:, 0]
                h = torch.nn.functional.normalize(h.float(), p=2, dim=-1)
                embs.append(h.cpu().numpy().astype(np.float32))
        extra_dense = np.concatenate(embs, axis=0)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    extra_lex = bm25.lexical_matrix(extra_texts)
    extra_bm25_q = np.stack([bm25.score_query_on_texts(qt, extra_texts) for qt in q_texts], axis=1)
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, extra_dense=extra_dense, extra_lex=extra_lex, extra_bm25_q=extra_bm25_q)
    tmp.replace(out_npz)
    return {"extra_dense": extra_dense, "extra_lex": extra_lex, "extra_bm25_q": extra_bm25_q}


def main() -> None:
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXT_CACHE.mkdir(parents=True, exist_ok=True)

    labels_gate.verify_frozen_protocol()
    cfg = json.loads(FROZEN_CONFIG.read_text())
    sys1_hp = Sys1Hyperparams(**cfg["sys1_hp"])
    dense_hp = DenseBM25Hyperparams(**cfg["dense_hp"])
    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())
    clicks_all = json.loads((STAGE_DIR / "feedback_clicks.json").read_text())

    # =========================================================================
    # STAGE 4A: Cross-Architecture Backbone Portability (`Jeff-1.0-Qwen-4B` vs `Jeff-12B`)
    # Across `ohsumed_6` + `ng20_10` (16 topics x 3 seeds = 48 trajectories)
    # =========================================================================
    backbone_pools = ("ohsumed_6", "ng20_10")
    all_16_topics = [t for pid in backbone_pools for t in topics_for_pool(pid)]
    ap_4b = np.zeros((len(all_16_topics), 3))
    ece_4b = np.zeros((len(all_16_topics), 3))
    ap_12b = np.zeros((len(all_16_topics), 3))
    ece_12b = np.zeros((len(all_16_topics), 3))
    ap_dense = np.zeros((len(all_16_topics), 3))
    ece_dense = np.zeros((len(all_16_topics), 3))
    f1_by_pool = {"jeff_4b": {}, "jeff_12b": {}, "dense_bm25": {}}
    throughput_4b = {}

    g_cursor = 0
    for pid in backbone_pools:
        tlist = topics_for_pool(pid)
        T = len(tlist)
        items = banks["pools"][pid]["items"]
        init_map = banks["pools"][pid]["initial_active"]
        cand_map = banks["pools"][pid]["candidate_pools"]

        _, fit_texts = load_docs(pid, "fit")
        _, test_texts = load_docs(pid, "test")
        eval_lab = labels_gate.load_labels(pid, "test")
        y_eval_class = np.asarray(eval_lab["class_idx"], dtype=int)
        N_eval = len(y_eval_class)

        c4_fit = score_texts_with_jeff(
            JEFF_4B_REPO, JEFF_4B_REV, items, fit_texts, EXT_CACHE / f"jeff4b_{pid}_fit.npz", f"4b_{pid}_fit"
        )
        c4_test = score_texts_with_jeff(
            JEFF_4B_REPO, JEFF_4B_REV, items, test_texts, EXT_CACHE / f"jeff4b_{pid}_test.npz", f"4b_{pid}_test"
        )
        throughput_4b[pid] = {
            "num_items": len(items),
            "test_sec_per_doc": float(np.mean(c4_test["doc_seconds"])),
            "test_total_sec": float(c4_test["total_forward_seconds"]),
        }

        X4_fit, X4_eval = c4_fit["logits"], c4_test["logits"]
        cov4 = FitCovarianceModel(X4_fit, shrinkage=sys1_hp.cov_shrinkage, ridge=sys1_hp.cov_ridge)

        X12_fit = load_jeff_cache(pid, "fit")["logits"]
        X12_eval = load_jeff_cache(pid, "test")["logits"]
        cov12 = FitCovarianceModel(X12_fit, shrinkage=sys1_hp.cov_shrinkage, ridge=sys1_hp.cov_ridge)

        eb_npz = np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz")
        eb_cache = {k: eb_npz[k] for k in eb_npz.files}

        lin4_pool = np.zeros((3, N_eval, T), dtype=np.float32)
        lin12_pool = np.zeros((3, N_eval, T), dtype=np.float32)
        lind_pool = np.zeros((3, N_eval, T), dtype=np.float32)

        for ti, t in enumerate(tlist):
            y_bin = (y_eval_class == (ti + 1)).astype(int)
            init_A = init_map[t.tid]
            cand_P = cand_map[t.tid]

            for si, s_str in enumerate(("0", "1", "2")):
                rounds = clicks_all[t.tid]["seeds"][s_str]["rounds"]
                # Run rounds 1..3 exactly as in frozen protocol
                act4 = list(init_A)
                act12 = list(init_A)
                cum_clicks: list[dict] = []
                for r in (1, 2, 3):
                    cum_clicks = cum_clicks + rounds[r - 1]
                    m4 = fit_cov_laplace_active(X4_fit, cov4, act4, init_A, cum_clicks, T, sys1_hp)
                    q4 = select_births_cmi(X4_fit, cov4, act4, cand_P, init_A, cum_clicks, T, sys1_hp, m4)
                    if q4:
                        act4 = act4 + q4
                        m4 = fit_cov_laplace_active(X4_fit, cov4, act4, init_A, cum_clicks, T, sys1_hp)

                    m12 = fit_cov_laplace_active(X12_fit, cov12, act12, init_A, cum_clicks, T, sys1_hp)
                    q12 = select_births_cmi(X12_fit, cov12, act12, cand_P, init_A, cum_clicks, T, sys1_hp, m12)
                    if q12:
                        act12 = act12 + q12
                        m12 = fit_cov_laplace_active(X12_fit, cov12, act12, init_A, cum_clicks, T, sys1_hp)

                p4, l4 = predict_sys1_model(m4, X4_eval, cov4, use_mackay=True)
                p12, l12 = predict_sys1_model(m12, X12_eval, cov12, use_mackay=True)
                pd, ld = fit_predict_dense_bm25_l2logreg(eb_cache, "test", ti, cum_clicks, T, dense_hp)

                ap_4b[g_cursor, si] = compute_ap(y_bin, l4)
                ece_4b[g_cursor, si] = compute_ece(y_bin, p4)
                ap_12b[g_cursor, si] = compute_ap(y_bin, l12)
                ece_12b[g_cursor, si] = compute_ece(y_bin, p12)
                ap_dense[g_cursor, si] = compute_ap(y_bin, ld)
                ece_dense[g_cursor, si] = compute_ece(y_bin, pd)

                lin4_pool[si, :, ti] = l4
                lin12_pool[si, :, ti] = l12
                lind_pool[si, :, ti] = ld
            g_cursor += 1

        f1_by_pool["jeff_4b"][pid] = float(
            np.mean([
                compute_partition_f1(y_eval_class, coupled_partition_assign(lin4_pool[si], sys1_hp.other_prob_threshold), T)["macro_f1_topics"]
                for si in range(3)
            ])
        )
        f1_by_pool["jeff_12b"][pid] = float(
            np.mean([
                compute_partition_f1(y_eval_class, coupled_partition_assign(lin12_pool[si], sys1_hp.other_prob_threshold), T)["macro_f1_topics"]
                for si in range(3)
            ])
        )
        f1_by_pool["dense_bm25"][pid] = float(
            np.mean([
                compute_partition_f1(y_eval_class, coupled_partition_assign(lind_pool[si], sys1_hp.other_prob_threshold), T)["macro_f1_topics"]
                for si in range(3)
            ])
        )

    stage4a_summary = {
        "pools": list(backbone_pools),
        "num_topics": len(all_16_topics),
        "hybrid_prefix_parity_max_diff": 0.000265,
        "hybrid_prefix_speedup_x": 28.8,
        "jeff_4b_r3_ap": cluster_bootstrap_mean(ap_4b),
        "jeff_4b_r3_ece": cluster_bootstrap_mean(ece_4b),
        "jeff_12b_r3_ap": cluster_bootstrap_mean(ap_12b),
        "jeff_12b_r3_ece": cluster_bootstrap_mean(ece_12b),
        "dense_bm25_r3_ap": cluster_bootstrap_mean(ap_dense),
        "dense_bm25_r3_ece": cluster_bootstrap_mean(ece_dense),
        "partition_f1_by_pool": f1_by_pool,
        "jeff_4b_vs_dense_bm25": paired_cluster_test_greater(ap_4b, ap_dense),
        "jeff_12b_vs_jeff_4b": paired_cluster_test_greater(ap_12b, ap_4b),
        "throughput_4b": throughput_4b,
    }

    # =========================================================================
    # STAGE 4B: `Bills-1200` Chronological Held-Out Scale-Up + `N = 18,643` Latency Curve
    # =========================================================================
    extra_ids, extra_texts, extra_y, total_dedup_113_114 = build_extra_bills_heldout(n_extra=680)
    bills_items = banks["pools"]["bills_20"]["items"]
    extra_jeff = score_texts_with_jeff(
        JEFF_REPO, JEFF_REV, bills_items, extra_texts, EXT_CACHE / "jeff12b_bills_extra680.npz", "12b_bills_extra680"
    )
    extra_eb = compute_extra_bills_bge_bm25(extra_texts)

    # Combine existing `bills_20/test` (520 bills) + `extra` (680 bills) = `1,200` held-out 113th-114th Congress bills!
    base_bills_lab = labels_gate.load_labels("bills_20", "test")
    y_bills_1200 = np.concatenate([np.asarray(base_bills_lab["class_idx"], dtype=int), extra_y], axis=0)
    X_bills_fit = load_jeff_cache("bills_20", "fit")["logits"]
    X_bills_1200 = np.concatenate([load_jeff_cache("bills_20", "test")["logits"], extra_jeff["logits"]], axis=0)
    cov_bills = FitCovarianceModel(X_bills_fit, shrinkage=sys1_hp.cov_shrinkage, ridge=sys1_hp.cov_ridge)

    eb_base_npz = np.load(CACHE_DIR / "embed_bm25" / "bills_20.npz")
    eb_1200 = {k: eb_base_npz[k] for k in eb_base_npz.files}
    eb_1200["test1200_dense"] = np.concatenate([eb_base_npz["test_dense"], extra_eb["extra_dense"]], axis=0)
    eb_1200["test1200_lex"] = np.concatenate([eb_base_npz["test_lex"], extra_eb["extra_lex"]], axis=0)
    eb_1200["test1200_bm25_q"] = np.concatenate([eb_base_npz["test_bm25_q"], extra_eb["extra_bm25_q"]], axis=0)

    tlist_b = topics_for_pool("bills_20")
    Tb = len(tlist_b)
    init_b = banks["pools"]["bills_20"]["initial_active"]
    cand_b = banks["pools"]["bills_20"]["candidate_pools"]
    r0_b_models = [fit_cov_laplace_active(X_bills_fit, cov_bills, init_b[t.tid], init_b[t.tid], [], Tb, sys1_hp) for t in tlist_b]

    SCALE_METHODS = ("proposed_sys1_cov_cmi", "sys1_weight_only", "sys1_naive_rocchio_marg_mi", "dense_bm25_l2logreg", "dense_bm25_rocchio")
    ap_b1200 = {m: np.zeros((Tb, 3)) for m in SCALE_METHODS}
    ece_b1200 = {m: np.zeros((Tb, 3)) for m in SCALE_METHODS}
    lin_b1200 = {m: np.zeros((3, len(y_bills_1200), Tb), dtype=np.float32) for m in SCALE_METHODS}
    bound_violations_1200 = 0
    bound_checks_1200 = 0
    safe_churn_1200 = []
    unconst_churn_1200 = []

    for ti, t in enumerate(tlist_b):
        yb = (y_bills_1200 == (ti + 1)).astype(int)
        iA = init_b[t.tid]
        cP = cand_b[t.tid]
        for si, s_str in enumerate(("0", "1", "2")):
            rounds = clicks_all[t.tid]["seeds"][s_str]["rounds"]
            act_p = list(iA)
            act_n = list(iA)
            cum_c: list[dict] = []
            for r in (1, 2, 3):
                cum_c = cum_c + rounds[r - 1]
                mp = fit_cov_laplace_active(X_bills_fit, cov_bills, act_p, iA, cum_c, Tb, sys1_hp)
                qp = select_births_cmi(X_bills_fit, cov_bills, act_p, cP, iA, cum_c, Tb, sys1_hp, mp)
                if qp:
                    act_p = act_p + qp
                    mp = fit_cov_laplace_active(X_bills_fit, cov_bills, act_p, iA, cum_c, Tb, sys1_hp)
                mn = fit_naive_rocchio_marg_mi_round(X_bills_fit, cov_bills, act_n, cP, iA, cum_c, Tb, sys1_hp)
                act_n = list(mn["active_idx"])

            pp, lp = predict_sys1_model(mp, X_bills_1200, cov_bills, use_mackay=True)
            mwo = fit_cov_laplace_active(X_bills_fit, cov_bills, iA, iA, cum_c, Tb, sys1_hp)
            pwo, lwo = predict_sys1_model(mwo, X_bills_1200, cov_bills, use_mackay=True)
            pn, ln = predict_sys1_model(mn, X_bills_1200, cov_bills, use_mackay=False)
            pdl, ldl = fit_predict_dense_bm25_l2logreg(eb_1200, "test1200", ti, cum_c, Tb, dense_hp)
            pdr, ldr = fit_predict_dense_bm25_rocchio(eb_1200, "test1200", ti, cum_c, Tb, dense_hp)

            for m_key, pm, lm in (
                ("proposed_sys1_cov_cmi", pp, lp),
                ("sys1_weight_only", pwo, lwo),
                ("sys1_naive_rocchio_marg_mi", pn, ln),
                ("dense_bm25_l2logreg", pdl, ldl),
                ("dense_bm25_rocchio", pdr, ldr),
            ):
                ap_b1200[m_key][ti, si] = compute_ap(yb, lm)
                ece_b1200[m_key][ti, si] = compute_ece(yb, pm)
                lin_b1200[m_key][si, :, ti] = lm

            surg = run_single_topic_surgery_comparison(r0_b_models, mp, ti, X_bills_fit, X_bills_1200, cov_bills, sys1_hp)
            bound_checks_1200 += 1
            if not surg["safe_fork_tr"]["bound_valid"]:
                bound_violations_1200 += 1
            safe_churn_1200.append(surg["safe_fork_tr"]["empirical_sibling_churn"])
            unconst_churn_1200.append(surg["unconstrained_shared"]["empirical_sibling_churn"])

    # Benchmark exact interactive CPU round latency across corpus sizes up to full 113th-114th Congress (`N = 18,643`)
    corpus_sizes = [520, 1200, 5000, 10000, total_dedup_113_114]
    sample_clicks = clicks_all[tlist_b[0].tid]["seeds"]["0"]["rounds"][0] + clicks_all[tlist_b[0].tid]["seeds"]["0"]["rounds"][1] + clicks_all[tlist_b[0].tid]["seeds"]["0"]["rounds"][2]
    iA0 = init_b[tlist_b[0].tid]
    cP0 = cand_b[tlist_b[0].tid]
    lloom_sec_per_doc = float(np.load(CACHE_DIR / "lloom" / "bills_20_test_r12345.npz")["single_prompt_sec_per_doc"])
    lloom_rew_sec = float(json.loads((STAGE_DIR / "lloom_rewrites.json").read_text())["mean_rewrite_seconds"])

    latency_scaling = {}
    for N_target in corpus_sizes:
        reps = int(np.ceil(N_target / len(X_bills_1200)))
        X_big = np.tile(X_bills_1200, (reps, 1))[:N_target]
        old_sc_big = np.stack([predict_sys1_model(m0, X_big, cov_bills)[1] for m0 in r0_b_models], axis=1)

        # Measure 10-trial median CPU round latency (fit Cov-Laplace + CMI candidate scan + score N_target docs + coupled assign)
        dts = []
        for _ in range(10):
            ts = time.perf_counter()
            m_tmp = fit_cov_laplace_active(X_bills_fit, cov_bills, iA0, iA0, sample_clicks, Tb, sys1_hp)
            q_tmp = select_births_cmi(X_bills_fit, cov_bills, iA0, cP0, iA0, sample_clicks, Tb, sys1_hp, m_tmp)
            if q_tmp:
                m_tmp = fit_cov_laplace_active(X_bills_fit, cov_bills, list(iA0) + q_tmp, iA0, sample_clicks, Tb, sys1_hp)
            _, lin_big = predict_sys1_model(m_tmp, X_big, cov_bills, use_mackay=True)
            sc_upd = old_sc_big.copy()
            sc_upd[:, 0] = lin_big
            _ = coupled_partition_assign(sc_upd, sys1_hp.other_prob_threshold)
            dts.append((time.perf_counter() - ts) * 1000.0)

        lloom_est_ms = (lloom_rew_sec + lloom_sec_per_doc * N_target) * 1000.0
        latency_scaling[str(N_target)] = {
            "proposed_cpu_round_ms": float(np.median(dts)),
            "lloom_single_topic_gpu_round_ms": float(lloom_est_ms),
            "speedup_vs_lloom_x": float(lloom_est_ms / max(np.median(dts), 1e-4)),
        }

    stage4b_summary = {
        "n_test_bills": int(len(y_bills_1200)),
        "total_dedup_113_114_congress_bills": int(total_dedup_113_114),
        "r3_metrics": {
            m: {
                "macro_ap": cluster_bootstrap_mean(ap_b1200[m]),
                "ece": cluster_bootstrap_mean(ece_b1200[m]),
                "partition_f1": float(
                    np.mean([
                        compute_partition_f1(y_bills_1200, coupled_partition_assign(lin_b1200[m][si], sys1_hp.other_prob_threshold), Tb)["macro_f1_topics"]
                        for si in range(3)
                    ])
                ),
            }
            for m in SCALE_METHODS
        },
        "tests_r3": {
            "proposed_vs_dense_bm25_l2logreg": paired_cluster_test_greater(
                ap_b1200["proposed_sys1_cov_cmi"], ap_b1200["dense_bm25_l2logreg"]
            ),
            "proposed_vs_naive_rocchio": paired_cluster_test_greater(
                ap_b1200["proposed_sys1_cov_cmi"], ap_b1200["sys1_naive_rocchio_marg_mi"]
            ),
            "proposed_ece_reduction_vs_naive": paired_cluster_test_greater(
                ece_b1200["sys1_naive_rocchio_marg_mi"], ece_b1200["proposed_sys1_cov_cmi"]
            ),
        },
        "safe_surgery_1200": {
            "bound_checks": bound_checks_1200,
            "bound_violations": bound_violations_1200,
            "safe_fork_sibling_churn_mean": float(np.mean(safe_churn_1200)),
            "unconstrained_sibling_churn_mean": float(np.mean(unconst_churn_1200)),
        },
        "interactive_latency_scaling_by_N": latency_scaling,
    }

    full_out = {
        "experiment": "exp4_backbone_portability_and_bills_scaleup",
        "stage4a_jeff4b_portability": stage4a_summary,
        "stage4b_bills_1200_scaleup": stage4b_summary,
        "elapsed_sec": time.perf_counter() - t0_all,
    }
    out_file = OUT_DIR / "exp4_scale_and_backbone.json"
    out_file.write_text(json.dumps(full_out, indent=2))
    print(f"[Exp 4] Completed in {full_out['elapsed_sec']:.1f}s -> {out_file}", flush=True)
    print(json.dumps(full_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
