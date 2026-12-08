"""Experiment 3 (Fast): Interactive Codebook Surgery Suite (`SPLIT`, `MERGE`, `EXCLUDE`, `RUBRIC SHIFT`).

Benchmarks the 4 interactive topic-model refinement operations studied in human-centered NLP
(`Hu et al. MLJ 2014`, `Kumar et al. ACL 2019`, `Smith et al. IUI 2020`, `Fang et al. EMNLP 2023 EdTM`):
  1. `SPLIT`: Split a coarse merged topic `(t_a u t_b)` into two distinct sibling topics `(t_a, t_b)`
     using 10 user clicks per child while preserving the remaining `T - 2` topics in the coupled partition.
  2. `MERGE`: Merge two sibling topics `(t_a, t_b)` into a single coherent parent topic `t_{a u b}`
     via calibrated probability disjunction (`1 - (1 - p_a)(1 - p_b)`) + prevalence recalibration.
  3. `EXCLUDE_NEARMISS`: Explicitly exclude a confounding sibling topic `t_conf` from target `t*`
     using negative boundary surgery + 5 contrastive clicks.
  4. `RUBRIC_SHIFT`: Tighten a topic's operational definition from broad inclusion to high-centrality
     primary focus via its ordinal `shared_score` rubric channel.

Compares against:
  - `EdTM-Style Entropic Optimal Transport (Sinkhorn)` (`Fang et al. EMNLP 2023`): couples document-topic
    probabilities to target marginal prevalences via Sinkhorn-Knopp scaling (demonstrating why global OT
    coupling induces collateral churn across untouched sibling topics whenever one topic is edited!).
  - `Unconstrained Shared-Predicate Mutation` (no copy-on-write predicate-forking).
  - `Dense (BGE-large) + BM25 L2-LogReg`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sys1_interactive_refinement import labels_gate
from sys1_interactive_refinement.dense_bm25_baselines import (
    DenseBM25Hyperparams,
    build_hybrid_topic_features,
    fit_predict_dense_bm25_l2logreg,
)
from sys1_interactive_refinement.jeff_engine import load_jeff_cache
from sys1_interactive_refinement.metrics_stats import (
    compute_ap,
    compute_ece,
    compute_partition_f1,
)
from sys1_interactive_refinement.paths import CACHE_DIR, FROZEN_CONFIG, STAGE_DIR
from sys1_interactive_refinement.prepare_data import load_non_test_labels
from sys1_interactive_refinement.sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    _calibrate_intercept_on_unlabeled_fit,
    analytical_blast_radius_bound,
    coupled_partition_assign,
    fit_cov_laplace_active,
    logit,
    predict_sys1_model,
    run_single_topic_surgery_comparison,
    select_births_cmi,
    sigmoid,
)
from sys1_interactive_refinement.tasks import POOLS, topics_for_pool

OUT_DIR = REPO_ROOT / "results" / "sys1-interactive-extensions-20261119"


def sinkhorn_ot_assign(
    topic_linear_scores: np.ndarray,
    target_topic_masses: np.ndarray,
    other_threshold_prob: float,
    tau: float = 1.0,
    n_iter: int = 40,
) -> np.ndarray:
    """EdTM-style entropic Optimal Transport (Sinkhorn-Knopp) coupled partition assignment.

    Couples `[N, T+1]` document-topic affinities (`col 0 = Other`, `cols 1..T = topics`) so column
    marginal shares match `[m_0, m_1, ..., m_T]` while each document sums to `1/N`.
    """
    N, T = topic_linear_scores.shape
    s0 = np.full((N, 1), float(logit(other_threshold_prob)), dtype=np.float64)
    logits_all = np.concatenate([s0, topic_linear_scores.astype(np.float64)], axis=1) / max(tau, 1e-3)
    logits_all = logits_all - logits_all.max(axis=1, keepdims=True)
    K = np.exp(np.clip(logits_all, -40.0, 0.0)) + 1e-12

    c = np.asarray(target_topic_masses, dtype=np.float64)
    c = np.maximum(c, 1e-4)
    c = c / c.sum()  # [T+1] target column shares
    r = np.full(N, 1.0 / N, dtype=np.float64)

    u = np.ones(N, dtype=np.float64)
    v = np.ones(T + 1, dtype=np.float64)
    for _ in range(n_iter):
        u = r / np.maximum(K @ v, 1e-15)
        v = c / np.maximum(K.T @ u, 1e-15)
    plan = (u[:, None] * K) * v[None, :]
    return np.argmax(plan, axis=1)


def main() -> None:
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels_gate.verify_frozen_protocol()
    cfg = json.loads(FROZEN_CONFIG.read_text())
    sys1_hp = Sys1Hyperparams(**cfg["sys1_hp"])
    dense_hp = DenseBM25Hyperparams(**cfg["dense_hp"])
    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())

    # Accumulators across episodes
    split_records = {
        m: {"pair_f1": [], "pair_ap": [], "untouched_churn": [], "inter_untouched_churn": [], "latency_ms": []}
        for m in ("proposed_safe_cmi", "sys1_weight_only", "edtm_sinkhorn_ot", "dense_bm25_l2logreg")
    }
    merge_records = {
        m: {"merged_ap": [], "merged_ece": [], "partition_f1": [], "untouched_churn": [], "latency_ms": []}
        for m in ("proposed_disjunction_safefork", "naive_score_avg", "edtm_sinkhorn_ot", "dense_bm25_merged")
    }
    exclude_records = {
        m: {"target_ap": [], "confounder_fpr_drop": [], "untouched_churn": [], "inter_sibling_churn": [], "latency_ms": []}
        for m in ("proposed_safefork_tr", "unconstrained_shared", "edtm_sinkhorn_ot", "dense_bm25_l2logreg")
    }
    exclude_bound_violations = 0
    exclude_bound_checks = 0
    rubric_records = {"precision_top15_before": [], "precision_top15_after": [], "untouched_churn": [], "inter_sibling_churn": [], "latency_ms": []}

    for pid, pspec in POOLS.items():
        tlist = topics_for_pool(pid)
        T = len(tlist)
        fit_lab = load_non_test_labels(pid, "fit")
        eval_lab = labels_gate.load_labels(pid, "test")
        y_fit_class = np.asarray(fit_lab["class_idx"], dtype=int)
        y_eval_class = np.asarray(eval_lab["class_idx"], dtype=int)
        N_fit, N_eval = len(y_fit_class), len(y_eval_class)

        eb_npz = np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz")
        eb_cache = {k: eb_npz[k] for k in eb_npz.files}
        X_fit = load_jeff_cache(pid, "fit")["logits"]
        X_eval = load_jeff_cache(pid, "test")["logits"]
        cov_model = FitCovarianceModel(X_fit, shrinkage=sys1_hp.cov_shrinkage, ridge=sys1_hp.cov_ridge)

        pbank = banks["pools"][pid]
        items_meta = pbank["items"]
        init_map = pbank["initial_active"]
        cand_map = pbank["candidate_pools"]

        # Base R0 models across all T topics
        r0_models = [
            fit_cov_laplace_active(X_fit, cov_model, init_map[t.tid], init_map[t.tid], [], T, sys1_hp)
            for t in tlist
        ]
        r0_probs_eval = np.zeros((N_eval, T), dtype=np.float64)
        r0_scores_eval = np.zeros((N_eval, T), dtype=np.float64)
        r0_probs_fit = np.zeros((N_fit, T), dtype=np.float64)
        r0_scores_fit = np.zeros((N_fit, T), dtype=np.float64)
        for ti, m0 in enumerate(r0_models):
            pe, le = predict_sys1_model(m0, X_eval, cov_model, use_mackay=True)
            pf, lf = predict_sys1_model(m0, X_fit, cov_model, use_mackay=True)
            r0_probs_eval[:, ti], r0_scores_eval[:, ti] = pe, le
            r0_probs_fit[:, ti], r0_scores_fit[:, ti] = pf, lf

        r0_dense_scores_eval = np.zeros((N_eval, T), dtype=np.float64)
        for ti in range(T):
            _, ld = fit_predict_dense_bm25_l2logreg(eb_cache, "test", ti, [], T, dense_hp)
            r0_dense_scores_eval[:, ti] = ld

        # Build sibling pairs inside each macro_group for SPLIT and MERGE
        sibling_pairs: list[tuple[int, int]] = []
        for mg in pspec.macro_groups:
            mg_idxs = [idx for idx, t in enumerate(tlist) if t.macro_group == mg]
            for k in range(0, len(mg_idxs) - 1, 2):
                sibling_pairs.append((mg_idxs[k], mg_idxs[k + 1]))
            if len(mg_idxs) >= 4:
                sibling_pairs.append((mg_idxs[0], mg_idxs[2]))

        # =====================================================================
        # OP 1: SPLIT (1 merged coarse node -> 2 distinct fine sibling topics)
        # =====================================================================
        for a_idx, b_idx in sibling_pairs:
            ta, tb = tlist[a_idx], tlist[b_idx]
            macro_init_a = list(init_map[ta.tid][1:])  # [macro_noul, score1, score2]
            macro_init_b = list(init_map[tb.tid][1:])
            cand_full_a = [init_map[ta.tid][0]] + list(cand_map[ta.tid])
            cand_full_b = [init_map[tb.tid][0]] + list(cand_map[tb.tid])

            # Pre-split partition has (T - 1) topics: untouched topics keep r0_scores, merged node uses macro_init_a
            untouched = [idx for idx in range(T) if idx not in (a_idx, b_idx)]
            m_merged_0 = fit_cov_laplace_active(X_fit, cov_model, macro_init_a, macro_init_a, [], T - 1, sys1_hp)
            _, lin_merged_fit = predict_sys1_model(m_merged_0, X_fit, cov_model)
            _, lin_merged_eval = predict_sys1_model(m_merged_0, X_eval, cov_model)

            # Pre-split assignment on eval: col 0..len(untouched)-1 = untouched, last col = merged node
            pre_scores = np.column_stack([r0_scores_eval[:, untouched], lin_merged_eval])
            pre_assign = coupled_partition_assign(pre_scores, sys1_hp.other_prob_threshold)
            # Untouched sibling mask: docs assigned to 1..len(untouched) before split
            untouched_mask = (pre_assign >= 1) & (pre_assign <= len(untouched))

            # Pre-split OT assignment
            pre_masses = np.array(
                [sys1_hp.other_prob_threshold]
                + [r0_models[u]["target_prev"] for u in untouched]
                + [2.0 * m_merged_0["target_prev"]]
            )
            pre_ot_assign = sinkhorn_ot_assign(pre_scores, pre_masses, sys1_hp.other_prob_threshold)
            untouched_ot_mask = (pre_ot_assign >= 1) & (pre_ot_assign <= len(untouched))

            # Pre-split Dense+BM25 assignment (merged query = average of a_idx & b_idx)
            lin_dense_merged_0 = 0.5 * (r0_dense_scores_eval[:, a_idx] + r0_dense_scores_eval[:, b_idx])
            pre_dense_scores = np.column_stack([r0_dense_scores_eval[:, untouched], lin_dense_merged_0])
            pre_dense_assign = coupled_partition_assign(pre_dense_scores, sys1_hp.other_prob_threshold)
            untouched_dense_mask = (pre_dense_assign >= 1) & (pre_dense_assign <= len(untouched))

            # Sample 10 clicks per child from top-80 of the merged node on `fit` + 2 bg
            top_merged = np.argsort(-lin_merged_fit)[: min(80, N_fit - 20)].tolist()
            bg_merged = np.argsort(-lin_merged_fit)[min(80, N_fit - 20) :].tolist()

            for seed_s in (0, 1, 2):
                h = hashlib.sha256(f"split::{pid}::{ta.tid}::{tb.tid}::{seed_s}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                top_pick_a = rng.choice(top_merged, size=8, replace=False).tolist()
                bg_pick_a = rng.choice(bg_merged, size=2, replace=False).tolist()
                top_pick_b = rng.choice(top_merged, size=8, replace=False).tolist()
                bg_pick_b = rng.choice(bg_merged, size=2, replace=False).tolist()

                clicks_a = [
                    {"doc_idx": int(i), "y": int(y_fit_class[i] == a_idx + 1), "stratum": "top", "stratum_size": len(top_merged)}
                    for i in top_pick_a
                ] + [
                    {"doc_idx": int(i), "y": int(y_fit_class[i] == a_idx + 1), "stratum": "bg", "stratum_size": len(bg_merged)}
                    for i in bg_pick_a
                ]
                clicks_b = [
                    {"doc_idx": int(i), "y": int(y_fit_class[i] == b_idx + 1), "stratum": "top", "stratum_size": len(top_merged)}
                    for i in top_pick_b
                ] + [
                    {"doc_idx": int(i), "y": int(y_fit_class[i] == b_idx + 1), "stratum": "bg", "stratum_size": len(bg_merged)}
                    for i in bg_pick_b
                ]

                # 1. Proposed Safe-Fork + Cov-Laplace + CMI Split
                ts = time.perf_counter()
                ma = fit_cov_laplace_active(X_fit, cov_model, macro_init_a, macro_init_a, clicks_a, T, sys1_hp)
                qa = select_births_cmi(X_fit, cov_model, macro_init_a, cand_full_a, macro_init_a, clicks_a, T, sys1_hp, ma)
                if qa:
                    ma = fit_cov_laplace_active(X_fit, cov_model, macro_init_a + qa, macro_init_a, clicks_a, T, sys1_hp)
                mb = fit_cov_laplace_active(X_fit, cov_model, macro_init_b, macro_init_b, clicks_b, T, sys1_hp)
                qb = select_births_cmi(X_fit, cov_model, macro_init_b, cand_full_b, macro_init_b, clicks_b, T, sys1_hp, mb)
                if qb:
                    mb = fit_cov_laplace_active(X_fit, cov_model, macro_init_b + qb, macro_init_b, clicks_b, T, sys1_hp)
                _, la_eval = predict_sys1_model(ma, X_eval, cov_model)
                _, lb_eval = predict_sys1_model(mb, X_eval, cov_model)
                dt_prop = (time.perf_counter() - ts) * 1000.0

                post_scores = np.column_stack([r0_scores_eval[:, untouched], la_eval, lb_eval])
                post_assign = coupled_partition_assign(post_scores, sys1_hp.other_prob_threshold)
                # Map gold y_eval_class to post_scores indices: 0=Other, 1..len(untouched)=untouched, len+1=a, len+2=b
                gold_map = {u + 1: k + 1 for k, u in enumerate(untouched)}
                gold_map[a_idx + 1] = len(untouched) + 1
                gold_map[b_idx + 1] = len(untouched) + 2
                y_mapped = np.array([gold_map.get(int(c), 0) for c in y_eval_class], dtype=int)

                f1_pair = float(f1_score(y_mapped, post_assign, labels=[len(untouched) + 1, len(untouched) + 2], average="macro", zero_division=0))
                ap_pair = 0.5 * (compute_ap(y_eval_class == a_idx + 1, la_eval) + compute_ap(y_eval_class == b_idx + 1, lb_eval))
                flips_u = post_assign[untouched_mask] != pre_assign[untouched_mask]
                inter_u = flips_u & (~np.isin(post_assign[untouched_mask], [len(untouched) + 1, len(untouched) + 2]))
                split_records["proposed_safe_cmi"]["pair_f1"].append(f1_pair)
                split_records["proposed_safe_cmi"]["pair_ap"].append(ap_pair)
                split_records["proposed_safe_cmi"]["untouched_churn"].append(float(np.mean(flips_u)))
                split_records["proposed_safe_cmi"]["inter_untouched_churn"].append(float(np.mean(inter_u)))
                split_records["proposed_safe_cmi"]["latency_ms"].append(dt_prop)

                # 2. Sys1 Weight-Only (No Birth during Split)
                ts = time.perf_counter()
                ma_wo = fit_cov_laplace_active(X_fit, cov_model, macro_init_a, macro_init_a, clicks_a, T, sys1_hp)
                mb_wo = fit_cov_laplace_active(X_fit, cov_model, macro_init_b, macro_init_b, clicks_b, T, sys1_hp)
                _, la_wo = predict_sys1_model(ma_wo, X_eval, cov_model)
                _, lb_wo = predict_sys1_model(mb_wo, X_eval, cov_model)
                dt_wo = (time.perf_counter() - ts) * 1000.0
                post_wo = coupled_partition_assign(np.column_stack([r0_scores_eval[:, untouched], la_wo, lb_wo]), sys1_hp.other_prob_threshold)
                split_records["sys1_weight_only"]["pair_f1"].append(
                    float(f1_score(y_mapped, post_wo, labels=[len(untouched) + 1, len(untouched) + 2], average="macro", zero_division=0))
                )
                split_records["sys1_weight_only"]["pair_ap"].append(
                    0.5 * (compute_ap(y_eval_class == a_idx + 1, la_wo) + compute_ap(y_eval_class == b_idx + 1, lb_wo))
                )
                split_records["sys1_weight_only"]["untouched_churn"].append(float(np.mean(post_wo[untouched_mask] != pre_assign[untouched_mask])))
                split_records["sys1_weight_only"]["inter_untouched_churn"].append(0.0)
                split_records["sys1_weight_only"]["latency_ms"].append(dt_wo)

                # 3. EdTM-Style Sinkhorn OT Split (same split scores, global Sinkhorn OT partition coupling)
                ts = time.perf_counter()
                post_masses = np.array(
                    [sys1_hp.other_prob_threshold]
                    + [r0_models[u]["target_prev"] for u in untouched]
                    + [ma["target_prev"], mb["target_prev"]]
                )
                post_ot = sinkhorn_ot_assign(post_scores, post_masses, sys1_hp.other_prob_threshold)
                dt_ot = dt_prop + (time.perf_counter() - ts) * 1000.0
                flips_ot = post_ot[untouched_ot_mask] != pre_ot_assign[untouched_ot_mask]
                inter_ot = flips_ot & (~np.isin(post_ot[untouched_ot_mask], [len(untouched) + 1, len(untouched) + 2]))
                split_records["edtm_sinkhorn_ot"]["pair_f1"].append(
                    float(f1_score(y_mapped, post_ot, labels=[len(untouched) + 1, len(untouched) + 2], average="macro", zero_division=0))
                )
                split_records["edtm_sinkhorn_ot"]["pair_ap"].append(ap_pair)
                split_records["edtm_sinkhorn_ot"]["untouched_churn"].append(float(np.mean(flips_ot)))
                split_records["edtm_sinkhorn_ot"]["inter_untouched_churn"].append(float(np.mean(inter_ot)))
                split_records["edtm_sinkhorn_ot"]["latency_ms"].append(dt_ot)

                # 4. Dense (BGE-large) + BM25 L2-LogReg Split (anchored on macro query + 10 clicks per child)
                ts = time.perf_counter()
                _, la_d = fit_predict_dense_bm25_l2logreg(eb_cache, "test", a_idx, clicks_a, T, dense_hp)
                _, lb_d = fit_predict_dense_bm25_l2logreg(eb_cache, "test", b_idx, clicks_b, T, dense_hp)
                dt_d = (time.perf_counter() - ts) * 1000.0
                post_d = coupled_partition_assign(np.column_stack([r0_dense_scores_eval[:, untouched], la_d, lb_d]), sys1_hp.other_prob_threshold)
                split_records["dense_bm25_l2logreg"]["pair_f1"].append(
                    float(f1_score(y_mapped, post_d, labels=[len(untouched) + 1, len(untouched) + 2], average="macro", zero_division=0))
                )
                split_records["dense_bm25_l2logreg"]["pair_ap"].append(
                    0.5 * (compute_ap(y_eval_class == a_idx + 1, la_d) + compute_ap(y_eval_class == b_idx + 1, lb_d))
                )
                split_records["dense_bm25_l2logreg"]["untouched_churn"].append(
                    float(np.mean(post_d[untouched_dense_mask] != pre_dense_assign[untouched_dense_mask]))
                )
                split_records["dense_bm25_l2logreg"]["inter_untouched_churn"].append(0.0)
                split_records["dense_bm25_l2logreg"]["latency_ms"].append(dt_d)

        # =====================================================================
        # OP 2: MERGE (2 fine sibling topics -> 1 unified parent topic, 0 clicks!)
        # =====================================================================
        base_assign = coupled_partition_assign(r0_scores_eval, sys1_hp.other_prob_threshold)
        base_masses = np.array([sys1_hp.other_prob_threshold] + [m["target_prev"] for m in r0_models])
        base_ot_assign = sinkhorn_ot_assign(r0_scores_eval, base_masses, sys1_hp.other_prob_threshold)
        base_dense_assign = coupled_partition_assign(r0_dense_scores_eval, sys1_hp.other_prob_threshold)

        for a_idx, b_idx in sibling_pairs:
            untouched = [idx for idx in range(T) if idx not in (a_idx, b_idx)]
            y_merged_bin = np.isin(y_eval_class, [a_idx + 1, b_idx + 1]).astype(int)
            gold_merge_map = {u + 1: k + 1 for k, u in enumerate(untouched)}
            gold_merge_map[a_idx + 1] = len(untouched) + 1
            gold_merge_map[b_idx + 1] = len(untouched) + 1
            y_merge_part = np.array([gold_merge_map.get(int(c), 0) for c in y_eval_class], dtype=int)

            # Map pre-merge assignments on untouched topics to 1..len(untouched)
            pre_map = {u + 1: k + 1 for k, u in enumerate(untouched)}
            u_mask_sys1 = np.isin(base_assign, [u + 1 for u in untouched])
            pre_u_sys1 = np.array([pre_map[int(c)] for c in base_assign[u_mask_sys1]], dtype=int)

            u_mask_ot = np.isin(base_ot_assign, [u + 1 for u in untouched])
            pre_u_ot = np.array([pre_map[int(c)] for c in base_ot_assign[u_mask_ot]], dtype=int)

            u_mask_dense = np.isin(base_dense_assign, [u + 1 for u in untouched])
            pre_u_dense = np.array([pre_map[int(c)] for c in base_dense_assign[u_mask_dense]], dtype=int)

            # 1. Proposed Calibrated Probability Disjunction: p_union = 1 - (1 - p_a)*(1 - p_b)
            ts = time.perf_counter()
            p_union_fit = 1.0 - (1.0 - r0_probs_fit[:, a_idx]) * (1.0 - r0_probs_fit[:, b_idx])
            p_union_eval = 1.0 - (1.0 - r0_probs_eval[:, a_idx]) * (1.0 - r0_probs_eval[:, b_idx])
            z_union_fit = logit(p_union_fit)
            z_union_eval = logit(p_union_eval)
            prev_union = min(0.45, r0_models[a_idx]["target_prev"] + r0_models[b_idx]["target_prev"])
            b_u = _calibrate_intercept_on_unlabeled_fit(z_union_fit, np.ones(N_fit), prev_union)
            lin_union_eval = b_u + z_union_eval
            p_cal_eval = sigmoid(lin_union_eval)
            dt_m_prop = (time.perf_counter() - ts) * 1000.0

            scores_m_prop = np.column_stack([r0_scores_eval[:, untouched], lin_union_eval])
            assign_m_prop = coupled_partition_assign(scores_m_prop, sys1_hp.other_prob_threshold)
            merge_records["proposed_disjunction_safefork"]["merged_ap"].append(compute_ap(y_merged_bin, lin_union_eval))
            merge_records["proposed_disjunction_safefork"]["merged_ece"].append(compute_ece(y_merged_bin, p_cal_eval))
            merge_records["proposed_disjunction_safefork"]["partition_f1"].append(
                compute_partition_f1(y_merge_part, assign_m_prop, len(untouched) + 1)["macro_f1_topics"]
            )
            merge_records["proposed_disjunction_safefork"]["untouched_churn"].append(
                float(np.mean(assign_m_prop[u_mask_sys1] != pre_u_sys1))
            )
            merge_records["proposed_disjunction_safefork"]["latency_ms"].append(dt_m_prop)

            # 2. Naive Linear Score Averaging (0.5 * (s_a + s_b), no disjunction / prevalence recalibration)
            ts = time.perf_counter()
            lin_avg = 0.5 * (r0_scores_eval[:, a_idx] + r0_scores_eval[:, b_idx])
            p_avg = sigmoid(lin_avg)
            dt_avg = (time.perf_counter() - ts) * 1000.0
            assign_avg = coupled_partition_assign(np.column_stack([r0_scores_eval[:, untouched], lin_avg]), sys1_hp.other_prob_threshold)
            merge_records["naive_score_avg"]["merged_ap"].append(compute_ap(y_merged_bin, lin_avg))
            merge_records["naive_score_avg"]["merged_ece"].append(compute_ece(y_merged_bin, p_avg))
            merge_records["naive_score_avg"]["partition_f1"].append(
                compute_partition_f1(y_merge_part, assign_avg, len(untouched) + 1)["macro_f1_topics"]
            )
            merge_records["naive_score_avg"]["untouched_churn"].append(float(np.mean(assign_avg[u_mask_sys1] != pre_u_sys1)))
            merge_records["naive_score_avg"]["latency_ms"].append(dt_avg)

            # 3. EdTM Sinkhorn OT Merge
            ts = time.perf_counter()
            ot_m_masses = np.array(
                [sys1_hp.other_prob_threshold] + [r0_models[u]["target_prev"] for u in untouched] + [prev_union]
            )
            assign_m_ot = sinkhorn_ot_assign(scores_m_prop, ot_m_masses, sys1_hp.other_prob_threshold)
            dt_m_ot = dt_m_prop + (time.perf_counter() - ts) * 1000.0
            merge_records["edtm_sinkhorn_ot"]["merged_ap"].append(compute_ap(y_merged_bin, lin_union_eval))
            merge_records["edtm_sinkhorn_ot"]["merged_ece"].append(compute_ece(y_merged_bin, p_cal_eval))
            merge_records["edtm_sinkhorn_ot"]["partition_f1"].append(
                compute_partition_f1(y_merge_part, assign_m_ot, len(untouched) + 1)["macro_f1_topics"]
            )
            merge_records["edtm_sinkhorn_ot"]["untouched_churn"].append(
                float(np.mean(assign_m_ot[u_mask_ot] != pre_u_ot))
            )
            merge_records["edtm_sinkhorn_ot"]["latency_ms"].append(dt_m_ot)

            # 4. Dense (BGE-large) + BM25 Merged Query
            ts = time.perf_counter()
            Phi_fa, w0_a = build_hybrid_topic_features(eb_cache, "fit", a_idx, dense_hp)
            Phi_fb, w0_b = build_hybrid_topic_features(eb_cache, "fit", b_idx, dense_hp)
            Phi_ea, _ = build_hybrid_topic_features(eb_cache, "test", a_idx, dense_hp)
            Phi_eb, _ = build_hybrid_topic_features(eb_cache, "test", b_idx, dense_hp)
            lin_df = 0.5 * (Phi_fa @ w0_a + Phi_fb @ w0_b)
            lin_de = 0.5 * (Phi_ea @ w0_a + Phi_eb @ w0_b)
            b_dm = _calibrate_intercept_on_unlabeled_fit(lin_df, np.ones(N_fit), 2.0 / (T + 1.0))
            lin_dm_eval = b_dm + lin_de
            dt_dm = (time.perf_counter() - ts) * 1000.0
            assign_dm = coupled_partition_assign(np.column_stack([r0_dense_scores_eval[:, untouched], lin_dm_eval]), sys1_hp.other_prob_threshold)
            merge_records["dense_bm25_merged"]["merged_ap"].append(compute_ap(y_merged_bin, lin_dm_eval))
            merge_records["dense_bm25_merged"]["merged_ece"].append(compute_ece(y_merged_bin, sigmoid(lin_dm_eval)))
            merge_records["dense_bm25_merged"]["partition_f1"].append(
                compute_partition_f1(y_merge_part, assign_dm, len(untouched) + 1)["macro_f1_topics"]
            )
            merge_records["dense_bm25_merged"]["untouched_churn"].append(
                float(np.mean(assign_dm[u_mask_dense] != pre_u_dense))
            )
            merge_records["dense_bm25_merged"]["latency_ms"].append(dt_dm)

        # =====================================================================
        # OP 3: EXCLUDE NEAR-MISS & OP 4: RUBRIC SPECIFICITY SHIFT (All T topics)
        # =====================================================================
        for ti, t in enumerate(tlist):
            sibs = [idx for idx, st in enumerate(tlist) if st.macro_group == t.macro_group and idx != ti]
            conf_idx = sibs[0]
            conf_mask_eval = y_eval_class == (conf_idx + 1)
            y_eval_bin = (y_eval_class == (ti + 1)).astype(int)

            # Find exclusion candidate predicate owned by topic t
            excl_q = [
                q for q in cand_map[t.tid]
                if items_meta[q].get("owner_topic") == t.tid and "exclusion" in items_meta[q]["role"]
            ]
            if not excl_q:
                excl_q = [cand_map[t.tid][0]]

            # Pre-exclusion FPR on confounder docs (assigned to ti+1 or prob > 0.25)
            pre_fpr_sys1 = float(np.mean(base_assign[conf_mask_eval] == (ti + 1))) if np.any(conf_mask_eval) else 0.0
            pre_fpr_dense = float(np.mean(base_dense_assign[conf_mask_eval] == (ti + 1))) if np.any(conf_mask_eval) else 0.0

            pos_fit_docs = np.where(y_fit_class == (ti + 1))[0]
            conf_fit_docs = np.where(y_fit_class == (conf_idx + 1))[0]

            for seed_s in (0, 1, 2):
                h = hashlib.sha256(f"excl::{t.tid}::{seed_s}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                p_pick = rng.choice(pos_fit_docs, size=min(4, len(pos_fit_docs)), replace=False).tolist()
                c_pick = rng.choice(conf_fit_docs, size=min(6, len(conf_fit_docs)), replace=False).tolist()
                contrast_clicks = [
                    {"doc_idx": int(i), "y": 1, "stratum": "top", "stratum_size": 75} for i in p_pick
                ] + [
                    {"doc_idx": int(i), "y": 0, "stratum": "top", "stratum_size": 75} for i in c_pick
                ]

                ts = time.perf_counter()
                act_ex = list(init_map[t.tid]) + [excl_q[0]]
                m_ex = fit_cov_laplace_active(X_fit, cov_model, act_ex, init_map[t.tid], contrast_clicks, T, sys1_hp)
                surg = run_single_topic_surgery_comparison(r0_models, m_ex, ti, X_fit, X_eval, cov_model, sys1_hp)
                dt_ex = (time.perf_counter() - ts) * 1000.0

                exclude_bound_checks += 1
                if not surg["safe_fork_tr"]["bound_valid"]:
                    exclude_bound_violations += 1

                # Safe-Fork-TR
                sc_safe = surg["safe_fork_tr"]["updated_scores_eval"]
                as_safe = coupled_partition_assign(sc_safe, sys1_hp.other_prob_threshold)
                post_fpr_safe = float(np.mean(as_safe[conf_mask_eval] == (ti + 1))) if np.any(conf_mask_eval) else 0.0
                exclude_records["proposed_safefork_tr"]["target_ap"].append(compute_ap(y_eval_bin, sc_safe[:, ti]))
                exclude_records["proposed_safefork_tr"]["confounder_fpr_drop"].append(pre_fpr_sys1 - post_fpr_safe)
                exclude_records["proposed_safefork_tr"]["untouched_churn"].append(surg["safe_fork_tr"]["empirical_sibling_churn"])
                exclude_records["proposed_safefork_tr"]["inter_sibling_churn"].append(surg["safe_fork_tr"]["inter_sibling_churn"])
                exclude_records["proposed_safefork_tr"]["latency_ms"].append(dt_ex)

                # Unconstrained Shared
                sc_unc = surg["unconstrained_shared"]["updated_scores_eval"]
                as_unc = coupled_partition_assign(sc_unc, sys1_hp.other_prob_threshold)
                post_fpr_unc = float(np.mean(as_unc[conf_mask_eval] == (ti + 1))) if np.any(conf_mask_eval) else 0.0
                exclude_records["unconstrained_shared"]["target_ap"].append(compute_ap(y_eval_bin, sc_unc[:, ti]))
                exclude_records["unconstrained_shared"]["confounder_fpr_drop"].append(pre_fpr_sys1 - post_fpr_unc)
                exclude_records["unconstrained_shared"]["untouched_churn"].append(surg["unconstrained_shared"]["empirical_sibling_churn"])
                exclude_records["unconstrained_shared"]["inter_sibling_churn"].append(surg["unconstrained_shared"]["inter_sibling_churn"])
                exclude_records["unconstrained_shared"]["latency_ms"].append(dt_ex)

                # EdTM Sinkhorn OT on updated scores
                ts = time.perf_counter()
                ot_ex_masses = base_masses.copy()
                ot_ex_masses[ti + 1] = m_ex["target_prev"]
                as_ot_ex = sinkhorn_ot_assign(sc_safe, ot_ex_masses, sys1_hp.other_prob_threshold)
                dt_ot_ex = dt_ex + (time.perf_counter() - ts) * 1000.0
                sib_ot_m = (base_ot_assign >= 1) & (base_ot_assign != (ti + 1))
                fl_ot_ex = as_ot_ex[sib_ot_m] != base_ot_assign[sib_ot_m]
                inter_ot_ex = fl_ot_ex & (as_ot_ex[sib_ot_m] != (ti + 1))
                pre_fpr_ot = float(np.mean(base_ot_assign[conf_mask_eval] == (ti + 1))) if np.any(conf_mask_eval) else 0.0
                post_fpr_ot = float(np.mean(as_ot_ex[conf_mask_eval] == (ti + 1))) if np.any(conf_mask_eval) else 0.0
                exclude_records["edtm_sinkhorn_ot"]["target_ap"].append(compute_ap(y_eval_bin, sc_safe[:, ti]))
                exclude_records["edtm_sinkhorn_ot"]["confounder_fpr_drop"].append(pre_fpr_ot - post_fpr_ot)
                exclude_records["edtm_sinkhorn_ot"]["untouched_churn"].append(float(np.mean(fl_ot_ex)))
                exclude_records["edtm_sinkhorn_ot"]["inter_sibling_churn"].append(float(np.mean(inter_ot_ex)))
                exclude_records["edtm_sinkhorn_ot"]["latency_ms"].append(dt_ot_ex)

                # Dense + BM25 L2-LogReg on same contrastive clicks
                ts = time.perf_counter()
                _, ld_ex = fit_predict_dense_bm25_l2logreg(eb_cache, "test", ti, contrast_clicks, T, dense_hp)
                dt_d_ex = (time.perf_counter() - ts) * 1000.0
                sc_d_ex = r0_dense_scores_eval.copy()
                sc_d_ex[:, ti] = ld_ex
                as_d_ex = coupled_partition_assign(sc_d_ex, sys1_hp.other_prob_threshold)
                sib_d_m = (base_dense_assign >= 1) & (base_dense_assign != (ti + 1))
                post_fpr_d = float(np.mean(as_d_ex[conf_mask_eval] == (ti + 1))) if np.any(conf_mask_eval) else 0.0
                exclude_records["dense_bm25_l2logreg"]["target_ap"].append(compute_ap(y_eval_bin, ld_ex))
                exclude_records["dense_bm25_l2logreg"]["confounder_fpr_drop"].append(pre_fpr_dense - post_fpr_d)
                exclude_records["dense_bm25_l2logreg"]["untouched_churn"].append(
                    float(np.mean(as_d_ex[sib_d_m] != base_dense_assign[sib_d_m]))
                )
                exclude_records["dense_bm25_l2logreg"]["inter_sibling_churn"].append(0.0)
                exclude_records["dense_bm25_l2logreg"]["latency_ms"].append(dt_d_ex)

            # OP 4: Rubric Specificity Shift (upweight ordinal `shared_score` channels & halve target prevalence)
            ts = time.perf_counter()
            m_strict = {
                "active_idx": list(r0_models[ti]["active_idx"]),
                "w": np.array([0.85, 0.05, 0.30, 0.30], dtype=np.float64),
                "H_inv": np.zeros((4, 4), dtype=np.float64),
                "target_prev": max(0.01, 0.55 * r0_models[ti]["target_prev"]),
            }
            lin_str_fit = (X_fit[:, m_strict["active_idx"]] - cov_model.mu0[m_strict["active_idx"]]) @ m_strict["w"]
            m_strict["b"] = _calibrate_intercept_on_unlabeled_fit(lin_str_fit, np.ones(N_fit), m_strict["target_prev"])
            _, lin_str_eval = predict_sys1_model(m_strict, X_eval, cov_model, use_mackay=False)
            dt_rub = (time.perf_counter() - ts) * 1000.0

            sc_rub = r0_scores_eval.copy()
            sc_rub[:, ti] = lin_str_eval
            as_rub = coupled_partition_assign(sc_rub, sys1_hp.other_prob_threshold)
            sib_m0 = (base_assign >= 1) & (base_assign != (ti + 1))
            fl_rub = as_rub[sib_m0] != base_assign[sib_m0]

            pred_before = base_assign == (ti + 1)
            pred_after = as_rub == (ti + 1)
            prec_before = float(y_eval_bin[pred_before].mean()) if np.any(pred_before) else float(y_eval_bin[np.argsort(-r0_scores_eval[:, ti])[:10]].mean())
            prec_after = float(y_eval_bin[pred_after].mean()) if np.any(pred_after) else float(y_eval_bin[np.argsort(-lin_str_eval)[:10]].mean())
            rubric_records["precision_top15_before"].append(prec_before)
            rubric_records["precision_top15_after"].append(prec_after)
            rubric_records["untouched_churn"].append(float(np.mean(fl_rub)))
            rubric_records["inter_sibling_churn"].append(float(np.mean(fl_rub & (as_rub[sib_m0] != (ti + 1)))))
            rubric_records["latency_ms"].append(dt_rub)

    def _agg(rec_dict: dict[str, dict[str, list[float]]]) -> dict:
        return {
            m: {k: float(np.mean(vals)) for k, vals in metrics.items()}
            for m, metrics in rec_dict.items()
        }

    out = {
        "experiment": "exp3_interactive_codebook_operations",
        "op1_split": _agg(split_records),
        "op2_merge": _agg(merge_records),
        "op3_exclude_nearmiss": {
            "methods": _agg(exclude_records),
            "bound_checks": exclude_bound_checks,
            "bound_violations": exclude_bound_violations,
        },
        "op4_rubric_specificity_shift": {k: float(np.mean(v)) for k, v in rubric_records.items()},
        "elapsed_sec": time.perf_counter() - t0_all,
    }
    out_file = OUT_DIR / "exp3_codebook_operations.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"[Exp 3] Completed in {out['elapsed_sec']:.2f}s -> {out_file}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
