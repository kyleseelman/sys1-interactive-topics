"""Unified split-agnostic multi-topic evaluation harness (NEVER imports `labels_gate`)."""

from __future__ import annotations

import json
import time
import numpy as np

from .dense_bm25_baselines import (
    DenseBM25Hyperparams,
    fit_predict_dense_bm25_l2logreg,
    fit_predict_dense_bm25_rocchio,
)
from .jeff_engine import load_jeff_cache
from .llm_baselines import RankSteerHyperparams, fit_predict_ranksteer
from .metrics_stats import (
    cluster_bootstrap_mean,
    compute_ap,
    compute_brier,
    compute_ece,
    compute_partition_f1,
    holm_bonferroni,
    paired_cluster_test_greater,
)
from .paths import CACHE_DIR, STAGE_DIR
from .sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    _calibrate_intercept_on_unlabeled_fit,
    analytical_blast_radius_bound,
    coupled_partition_assign,
    fit_cov_laplace_active,
    fit_naive_rocchio_marg_mi_round,
    ht_prevalence_posterior,
    predict_sys1_model,
    run_single_topic_surgery_comparison,
    select_births_cmi,
    sigmoid,
)
from .tasks import POOLS, TOPICS, topics_for_pool

METHODS = (
    "proposed_sys1_cov_cmi",
    "dense_bm25_l2logreg",
    "dense_bm25_rocchio",
    "sys1_naive_rocchio_marg_mi",
    "sys1_weight_only_nobirth",
    "ranksteer_llm",
    "lloom_rewrite",
)
ROUNDS = (0, 1, 2, 3, 4, 5)
SEEDS = ("0", "1", "2")


def evaluate_all_methods(
    eval_split: str,
    labels_by_pool: dict[str, dict],
    sys1_hp: Sys1Hyperparams,
    dense_hp: DenseBM25Hyperparams,
    rs_hp: RankSteerHyperparams,
) -> dict:
    """Evaluate all 7 methods across rounds 0..5, seeds 0..2, and all 36 topics on `eval_split`."""
    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())
    clicks_all = json.loads((STAGE_DIR / "feedback_clicks.json").read_text())
    rew_meta = json.loads((STAGE_DIR / "lloom_rewrites.json").read_text())

    n_topics_total = len(TOPICS)
    topic_id_to_global = {t.tid: idx for idx, t in enumerate(TOPICS)}

    # Storage: [method][metric] -> array [36, 3, 6]
    ap_mat = {m: np.zeros((n_topics_total, 3, 6), dtype=np.float64) for m in METHODS}
    ece_mat = {m: np.zeros((n_topics_total, 3, 6), dtype=np.float64) for m in METHODS}
    brier_mat = {m: np.zeros((n_topics_total, 3, 6), dtype=np.float64) for m in METHODS}
    update_ms_mat = {m: np.zeros((n_topics_total, 3, 6), dtype=np.float64) for m in METHODS}
    active_cnt_mat = {
        m: np.zeros((n_topics_total, 3, 6), dtype=np.float64)
        for m in ("proposed_sys1_cov_cmi", "sys1_naive_rocchio_marg_mi", "sys1_weight_only_nobirth")
    }

    # Coupled partition macro-F1 per (pool, seed, round) & intra-macro F1
    partition_f1: dict[str, dict[str, list[list[float]]]] = {m: {} for m in METHODS}
    intra_macro_f1: dict[str, dict[str, list[list[float]]]] = {m: {} for m in METHODS}

    # Single-topic collateral churn & blast-radius audit: [mode] -> [36, 3, 5] for rounds 1..5
    SURGERY_MODES = ("unconstrained_shared", "fork_only", "safe_fork_tr", "lloom_rewrite_single")
    sib_churn = {sm: np.zeros((n_topics_total, 3, 5), dtype=np.float64) for sm in SURGERY_MODES}
    inter_sib_churn = {sm: np.zeros((n_topics_total, 3, 5), dtype=np.float64) for sm in SURGERY_MODES}
    ana_bound_arr = {sm: np.zeros((n_topics_total, 3, 5), dtype=np.float64) for sm in ("fork_only", "safe_fork_tr")}
    single_ref_ap = {sm: np.zeros((n_topics_total, 3, 5), dtype=np.float64) for sm in ("fork_only", "safe_fork_tr", "unconstrained_shared")}
    bound_violations = 0
    total_bound_checks = 0

    timing_breakdown = {}

    for pid, pspec in POOLS.items():
        tlist = topics_for_pool(pid)
        T = len(tlist)
        y_class = np.asarray(labels_by_pool[pid]["class_idx"], dtype=int)
        N_eval = len(y_class)

        # Load caches
        eb_npz = np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz")
        eb_cache = {k: eb_npz[k] for k in eb_npz.files}
        jeff_fit = load_jeff_cache(pid, "fit")
        jeff_eval = load_jeff_cache(pid, eval_split)
        X_fit = jeff_fit["logits"]
        X_eval = jeff_eval["logits"]

        rs_fit_npz = np.load(CACHE_DIR / "ranksteer" / f"{pid}_fit.npz")
        rs_eval_npz = np.load(CACHE_DIR / "ranksteer" / f"{pid}_{eval_split}.npz")
        rs_fit = {k: rs_fit_npz[k] for k in rs_fit_npz.files}
        rs_eval = {k: rs_eval_npz[k] for k in rs_eval_npz.files}

        ll_fit_npz = np.load(CACHE_DIR / "lloom" / f"{pid}_fit_r12345.npz")
        ll_eval_npz = np.load(CACHE_DIR / "lloom" / f"{pid}_{eval_split}_r12345.npz")

        t_cov0 = time.perf_counter()
        cov_model = FitCovarianceModel(X_fit, shrinkage=sys1_hp.cov_shrinkage, ridge=sys1_hp.cov_ridge)
        cov_fit_ms = (time.perf_counter() - t_cov0) * 1000.0

        pbank = banks["pools"][pid]
        init_map = pbank["initial_active"]
        cand_map = pbank["candidate_pools"]

        lloom_1topic_rescore_ms = (
            float(rew_meta["mean_rewrite_seconds"]) * 1000.0
            + float(ll_eval_npz["single_prompt_sec_per_doc"]) * N_eval * 1000.0
        )
        timing_breakdown[pid] = {
            "n_eval_docs": N_eval,
            "num_bank_items": int(pbank["num_items"]),
            "jeff_eval_prefill_total_sec": float(jeff_eval["total_forward_seconds"]),
            "jeff_eval_sec_per_doc": float(np.mean(jeff_eval["doc_seconds"])),
            "cov_fit_ms": cov_fit_ms,
            "lloom_single_topic_round_latency_ms": lloom_1topic_rescore_ms,
            "ranksteer_eval_total_sec": float(rs_eval["total_forward_seconds"]),
        }

        # Precompute r=0 System-1 models across all T topics in pool (used as baseline for single-topic surgery)
        r0_sys1_models = [
            fit_cov_laplace_active(X_fit, cov_model, init_map[t.tid], init_map[t.tid], [], T, sys1_hp)
            for t in tlist
        ]

        # Precompute r=0 LLooM scores across all T topics for LLooM single-topic collateral churn
        r0_lloom_scores = np.zeros((N_eval, T), dtype=np.float32)
        prior_prev = 1.0 / (T + 1.0)
        ones_fit = np.ones(len(X_fit), dtype=np.float64)
        for ti in range(T):
            z0_f = rs_fit["z0"][:, ti].astype(np.float64)
            z0_e = rs_eval["z0"][:, ti].astype(np.float64)
            b0_l = _calibrate_intercept_on_unlabeled_fit(z0_f, ones_fit, prior_prev)
            r0_lloom_scores[:, ti] = (b0_l + z0_e).astype(np.float32)
        pred_old_lloom = coupled_partition_assign(r0_lloom_scores, sys1_hp.other_prob_threshold)

        # Store linear scores [seed_i, round_r, N_eval, T] for coupled partition F1
        pool_lin_scores = {m: np.zeros((3, 6, N_eval, T), dtype=np.float32) for m in METHODS}

        for ti, t in enumerate(tlist):
            g_idx = topic_id_to_global[t.tid]
            y_bin = (y_class == (ti + 1)).astype(int)
            init_A = init_map[t.tid]
            cand_P = cand_map[t.tid]

            for si, s_str in enumerate(SEEDS):
                s_rounds = clicks_all[t.tid]["seeds"][s_str]["rounds"]
                cum_clicks: list[dict] = []

                active_prop = list(init_A)
                active_naive = list(init_A)

                for r in ROUNDS:
                    if r >= 1:
                        cum_clicks = cum_clicks + s_rounds[r - 1]

                    # --- 1. Proposed: Sys1 Covariance-Laplace + Conditional MI + Safe Fork ---
                    t0 = time.perf_counter()
                    m_cur = fit_cov_laplace_active(
                        X_fit, cov_model, active_prop, init_A, cum_clicks, T, sys1_hp
                    )
                    if r >= 1:
                        new_qs = select_births_cmi(
                            X_fit, cov_model, active_prop, cand_P, init_A, cum_clicks, T, sys1_hp, m_cur
                        )
                        if new_qs:
                            active_prop = active_prop + new_qs
                            m_cur = fit_cov_laplace_active(
                                X_fit, cov_model, active_prop, init_A, cum_clicks, T, sys1_hp
                            )
                    p_prop, lin_prop = predict_sys1_model(m_cur, X_eval, cov_model, use_mackay=True)
                    dt_prop_ms = (time.perf_counter() - t0) * 1000.0

                    ap_mat["proposed_sys1_cov_cmi"][g_idx, si, r] = compute_ap(y_bin, lin_prop)
                    ece_mat["proposed_sys1_cov_cmi"][g_idx, si, r] = compute_ece(y_bin, p_prop)
                    brier_mat["proposed_sys1_cov_cmi"][g_idx, si, r] = compute_brier(y_bin, p_prop)
                    update_ms_mat["proposed_sys1_cov_cmi"][g_idx, si, r] = dt_prop_ms
                    active_cnt_mat["proposed_sys1_cov_cmi"][g_idx, si, r] = len(active_prop)
                    pool_lin_scores["proposed_sys1_cov_cmi"][si, r, :, ti] = lin_prop

                    # Single-topic surgery & blast-radius evaluation at r >= 1
                    if r >= 1:
                        surg = run_single_topic_surgery_comparison(
                            r0_sys1_models, m_cur, ti, X_fit, X_eval, cov_model, sys1_hp
                        )
                        for sm in ("unconstrained_shared", "fork_only", "safe_fork_tr"):
                            sib_churn[sm][g_idx, si, r - 1] = surg[sm]["empirical_sibling_churn"]
                            inter_sib_churn[sm][g_idx, si, r - 1] = surg[sm]["inter_sibling_churn"]
                            single_ref_ap[sm][g_idx, si, r - 1] = compute_ap(
                                y_bin, surg[sm]["updated_scores_eval"][:, ti]
                            )
                        for sm in ("fork_only", "safe_fork_tr"):
                            ana_bound_arr[sm][g_idx, si, r - 1] = surg[sm]["analytical_bound"]
                            total_bound_checks += 1
                            if not surg[sm]["bound_valid"]:
                                bound_violations += 1

                    # --- 2. Baseline #1a: Static Dense (BGE-large) + BM25 L2-Logistic Probe ---
                    t0 = time.perf_counter()
                    p_dlr, lin_dlr = fit_predict_dense_bm25_l2logreg(
                        eb_cache, eval_split, ti, cum_clicks, T, dense_hp
                    )
                    dt_dlr_ms = (time.perf_counter() - t0) * 1000.0
                    ap_mat["dense_bm25_l2logreg"][g_idx, si, r] = compute_ap(y_bin, lin_dlr)
                    ece_mat["dense_bm25_l2logreg"][g_idx, si, r] = compute_ece(y_bin, p_dlr)
                    brier_mat["dense_bm25_l2logreg"][g_idx, si, r] = compute_brier(y_bin, p_dlr)
                    update_ms_mat["dense_bm25_l2logreg"][g_idx, si, r] = dt_dlr_ms
                    pool_lin_scores["dense_bm25_l2logreg"][si, r, :, ti] = lin_dlr

                    # --- 3. Baseline #1b: Static Dense (BGE-large) + BM25 Rocchio Probe ---
                    t0 = time.perf_counter()
                    p_droc, lin_droc = fit_predict_dense_bm25_rocchio(
                        eb_cache, eval_split, ti, cum_clicks, T, dense_hp
                    )
                    dt_droc_ms = (time.perf_counter() - t0) * 1000.0
                    ap_mat["dense_bm25_rocchio"][g_idx, si, r] = compute_ap(y_bin, lin_droc)
                    ece_mat["dense_bm25_rocchio"][g_idx, si, r] = compute_ece(y_bin, p_droc)
                    brier_mat["dense_bm25_rocchio"][g_idx, si, r] = compute_brier(y_bin, p_droc)
                    update_ms_mat["dense_bm25_rocchio"][g_idx, si, r] = dt_droc_ms
                    pool_lin_scores["dense_bm25_rocchio"][si, r, :, ti] = lin_droc

                    # --- 4. Baseline #2: Sys1 Naive Sum-of-Log-Odds Rocchio + Marginal MI ---
                    t0 = time.perf_counter()
                    m_naive = fit_naive_rocchio_marg_mi_round(
                        X_fit, cov_model, active_naive, cand_P, init_A, cum_clicks, T, sys1_hp
                    )
                    active_naive = list(m_naive["active_idx"])
                    p_naive, lin_naive = predict_sys1_model(m_naive, X_eval, cov_model, use_mackay=False)
                    dt_naive_ms = (time.perf_counter() - t0) * 1000.0
                    ap_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = compute_ap(y_bin, lin_naive)
                    ece_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = compute_ece(y_bin, p_naive)
                    brier_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = compute_brier(y_bin, p_naive)
                    update_ms_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = dt_naive_ms
                    active_cnt_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = len(active_naive)
                    pool_lin_scores["sys1_naive_rocchio_marg_mi"][si, r, :, ti] = lin_naive

                    # --- 5. Baseline #3: Sys1 Weight-Update-Only (No Predicate Birth) ---
                    t0 = time.perf_counter()
                    m_wo = fit_cov_laplace_active(
                        X_fit, cov_model, init_A, init_A, cum_clicks, T, sys1_hp
                    )
                    p_wo, lin_wo = predict_sys1_model(m_wo, X_eval, cov_model, use_mackay=True)
                    dt_wo_ms = (time.perf_counter() - t0) * 1000.0
                    ap_mat["sys1_weight_only_nobirth"][g_idx, si, r] = compute_ap(y_bin, lin_wo)
                    ece_mat["sys1_weight_only_nobirth"][g_idx, si, r] = compute_ece(y_bin, p_wo)
                    brier_mat["sys1_weight_only_nobirth"][g_idx, si, r] = compute_brier(y_bin, p_wo)
                    update_ms_mat["sys1_weight_only_nobirth"][g_idx, si, r] = dt_wo_ms
                    active_cnt_mat["sys1_weight_only_nobirth"][g_idx, si, r] = len(init_A)
                    pool_lin_scores["sys1_weight_only_nobirth"][si, r, :, ti] = lin_wo

                    # --- 6. Baseline #4: RankSteer First-Token LLM Reranker Steering ---
                    t0 = time.perf_counter()
                    p_rs, lin_rs = fit_predict_ranksteer(
                        rs_fit, rs_eval, ti, cum_clicks, T, rs_hp
                    )
                    dt_rs_ms = (time.perf_counter() - t0) * 1000.0
                    ap_mat["ranksteer_llm"][g_idx, si, r] = compute_ap(y_bin, lin_rs)
                    ece_mat["ranksteer_llm"][g_idx, si, r] = compute_ece(y_bin, p_rs)
                    brier_mat["ranksteer_llm"][g_idx, si, r] = compute_brier(y_bin, p_rs)
                    update_ms_mat["ranksteer_llm"][g_idx, si, r] = dt_rs_ms
                    pool_lin_scores["ranksteer_llm"][si, r, :, ti] = lin_rs

                    # --- 7. Baseline #5: LLooM-Style Generative Criteria-Rewrite Loop ---
                    if r == 0:
                        lin_ll = r0_lloom_scores[:, ti]
                        p_ll = sigmoid(lin_ll.astype(np.float64)).astype(np.float32)
                        dt_ll_ms = 0.0
                    else:
                        lo_fit_r = ll_fit_npz["log_odds"][:, ti, si, r - 1].astype(np.float64)
                        lo_eval_r = ll_eval_npz["log_odds"][:, ti, si, r - 1].astype(np.float64)
                        # Raw LLooM P(Yes)/(P(Yes)+P(No)) = sigmoid(lo_eval_r) for calibration + ranking,
                        # and HT-prevalence calibrated log-odds for fair coupled partition thresholding!
                        p_ll = sigmoid(lo_eval_r).astype(np.float32)
                        t_prev = ht_prevalence_posterior(cum_clicks, prior_prev, sys1_hp.prior_pseudo_count)
                        b_ll = _calibrate_intercept_on_unlabeled_fit(
                            lo_fit_r, np.ones(len(lo_fit_r), dtype=np.float64), t_prev
                        )
                        lin_ll = (b_ll + lo_eval_r).astype(np.float32)
                        dt_ll_ms = lloom_1topic_rescore_ms

                        # Single-topic LLooM collateral churn on coupled partition
                        ll_new_scores = r0_lloom_scores.copy()
                        ll_new_scores[:, ti] = lin_ll
                        pred_new_lloom = coupled_partition_assign(ll_new_scores, sys1_hp.other_prob_threshold)
                        sib_m_l = (pred_old_lloom >= 1) & (pred_old_lloom != (ti + 1))
                        if np.any(sib_m_l):
                            fl_l = pred_new_lloom[sib_m_l] != pred_old_lloom[sib_m_l]
                            sib_churn["lloom_rewrite_single"][g_idx, si, r - 1] = float(np.mean(fl_l))
                            inter_sib_churn["lloom_rewrite_single"][g_idx, si, r - 1] = float(
                                np.mean(fl_l & (pred_new_lloom[sib_m_l] != (ti + 1)))
                            )

                    ap_mat["lloom_rewrite"][g_idx, si, r] = compute_ap(y_bin, lin_ll)
                    ece_mat["lloom_rewrite"][g_idx, si, r] = compute_ece(y_bin, p_ll)
                    brier_mat["lloom_rewrite"][g_idx, si, r] = compute_brier(y_bin, p_ll)
                    update_ms_mat["lloom_rewrite"][g_idx, si, r] = dt_ll_ms
                    pool_lin_scores["lloom_rewrite"][si, r, :, ti] = lin_ll

        # Coupled Partition Macro-F1 (full pool T+Other AND intra-macro sibling partitions!)
        for m in METHODS:
            f1_grid = [[0.0] * 6 for _ in range(3)]
            intra_grid = [[0.0] * 6 for _ in range(3)]
            for si in range(3):
                for r in ROUNDS:
                    pred_c = coupled_partition_assign(pool_lin_scores[m][si, r], sys1_hp.other_prob_threshold)
                    f1_grid[si][r] = compute_partition_f1(y_class, pred_c, T)["macro_f1_topics"]

                    # Intra-macro coupled sibling partitions (each macro_group + Other)
                    mg_f1s = []
                    for mg in pspec.macro_groups:
                        mg_indices = [idx for idx, t in enumerate(tlist) if t.macro_group == mg]
                        mg_classes = {idx + 1 for idx in mg_indices}
                        y_mg = np.array([c if c in mg_classes else 0 for c in y_class], dtype=int)
                        # Map mg_indices to 1..len(mg_indices)
                        remap = {idx + 1: k + 1 for k, idx in enumerate(mg_indices)}
                        y_mg_mapped = np.array([remap.get(c, 0) for c in y_mg], dtype=int)
                        sub_scores = pool_lin_scores[m][si, r][:, mg_indices]
                        pred_mg = coupled_partition_assign(sub_scores, sys1_hp.other_prob_threshold)
                        mg_f1s.append(compute_partition_f1(y_mg_mapped, pred_mg, len(mg_indices))["macro_f1_topics"])
                    intra_grid[si][r] = float(np.mean(mg_f1s))
            partition_f1[m][pid] = f1_grid
            intra_macro_f1[m][pid] = intra_grid

    # Summarize learning curves (r=0..5) and Round 3 primary endpoint
    learning_curves = {}
    for m in METHODS:
        learning_curves[m] = {
            "macro_ap_by_round": [float(ap_mat[m][:, :, r].mean()) for r in ROUNDS],
            "ece_by_round": [float(ece_mat[m][:, :, r].mean()) for r in ROUNDS],
            "brier_by_round": [float(brier_mat[m][:, :, r].mean()) for r in ROUNDS],
            "mean_update_ms_by_round": [float(update_ms_mat[m][:, :, r].mean()) for r in ROUNDS],
            "partition_f1_mean_by_round": [
                float(np.mean([np.mean([partition_f1[m][pid][si][r] for si in range(3)]) for pid in POOLS]))
                for r in ROUNDS
            ],
            "intra_macro_f1_mean_by_round": [
                float(np.mean([np.mean([intra_macro_f1[m][pid][si][r] for si in range(3)]) for pid in POOLS]))
                for r in ROUNDS
            ],
            "round3_ap_ci": cluster_bootstrap_mean(ap_mat[m][:, :, 3]),
            "round3_ece_ci": cluster_bootstrap_mean(ece_mat[m][:, :, 3]),
        }

    # Per-corpus Round 3 summary
    by_corpus_r3 = {}
    for pid in POOLS:
        idxs = [i for i, t in enumerate(TOPICS) if t.pool == pid]
        by_corpus_r3[pid] = {
            m: {
                "macro_ap": float(ap_mat[m][idxs, :, 3].mean()),
                "ece": float(ece_mat[m][idxs, :, 3].mean()),
                "partition_macro_f1": float(np.mean([partition_f1[m][pid][si][3] for si in range(3)])),
                "intra_macro_f1": float(np.mean([intra_macro_f1[m][pid][si][3] for si in range(3)])),
            }
            for m in METHODS
        }

    # Per-topic Round 3 AP table (3-seed mean)
    per_topic_r3 = {}
    for gi, t in enumerate(TOPICS):
        per_topic_r3[t.tid] = {
            "pool": t.pool,
            "macro_group": t.macro_group,
            "title": t.title,
            "ap_r3": {m: float(ap_mat[m][gi, :, 3].mean()) for m in METHODS},
            "ece_r3": {m: float(ece_mat[m][gi, :, 3].mean()) for m in METHODS},
            "active_preds_r3": float(active_cnt_mat["proposed_sys1_cov_cmi"][gi, :, 3].mean()),
        }

    # Collateral drift & blast-radius summary across rounds 1..5
    collateral_summary = {
        "total_bound_checks": total_bound_checks,
        "bound_violations": bound_violations,
        "modes": {
            sm: {
                "sibling_churn_by_round_1_to_5": [float(sib_churn[sm][:, :, ri].mean()) for ri in range(5)],
                "inter_sibling_churn_by_round_1_to_5": [float(inter_sib_churn[sm][:, :, ri].mean()) for ri in range(5)],
                "round3_sibling_churn_ci": cluster_bootstrap_mean(sib_churn[sm][:, :, 2]),
                **(
                    {
                        "analytical_bound_by_round_1_to_5": [
                            float(ana_bound_arr[sm][:, :, ri].mean()) for ri in range(5)
                        ],
                        "round3_analytical_bound_mean": float(ana_bound_arr[sm][:, :, 2].mean()),
                    }
                    if sm in ana_bound_arr
                    else {}
                ),
                **(
                    {
                        "single_refined_topic_ap_r3": float(single_ref_ap[sm][:, :, 2].mean()),
                    }
                    if sm in single_ref_ap
                    else {}
                ),
            }
            for sm in SURGERY_MODES
        },
    }

    # Paired statistical tests at Round 3 (15 clicks)
    prop_ap_r3 = ap_mat["proposed_sys1_cov_cmi"][:, :, 3]
    prop_ece_r3 = ece_mat["proposed_sys1_cov_cmi"][:, :, 3]

    primary_tests = {
        "K1_vs_dense_bm25_l2logreg_margin_0.02": paired_cluster_test_greater(
            prop_ap_r3, ap_mat["dense_bm25_l2logreg"][:, :, 3], margin=0.020
        ),
        "K1_vs_dense_bm25_l2logreg_zero_margin": paired_cluster_test_greater(
            prop_ap_r3, ap_mat["dense_bm25_l2logreg"][:, :, 3], margin=0.0
        ),
        "K2a_ap_vs_naive_rocchio_marg_mi": paired_cluster_test_greater(
            prop_ap_r3, ap_mat["sys1_naive_rocchio_marg_mi"][:, :, 3], margin=0.0
        ),
        "K2b_ece_reduction_vs_naive_rocchio_marg_mi": paired_cluster_test_greater(
            ece_mat["sys1_naive_rocchio_marg_mi"][:, :, 3], prop_ece_r3, margin=0.0
        ),
        "K3_noninferiority_vs_lloom_margin_neg0.02": paired_cluster_test_greater(
            prop_ap_r3, ap_mat["lloom_rewrite"][:, :, 3], margin=-0.020
        ),
        "K3_superiority_vs_lloom_zero_margin": paired_cluster_test_greater(
            prop_ap_r3, ap_mat["lloom_rewrite"][:, :, 3], margin=0.0
        ),
        "A1_vs_weight_only_nobirth": paired_cluster_test_greater(
            prop_ap_r3, ap_mat["sys1_weight_only_nobirth"][:, :, 3], margin=0.0
        ),
        "A2_vs_ranksteer_llm": paired_cluster_test_greater(
            prop_ap_r3, ap_mat["ranksteer_llm"][:, :, 3], margin=0.0
        ),
        "A3_vs_dense_bm25_rocchio": paired_cluster_test_greater(
            prop_ap_r3, ap_mat["dense_bm25_rocchio"][:, :, 3], margin=0.0
        ),
        "A4_churn_reduction_safe_vs_unconstrained": paired_cluster_test_greater(
            sib_churn["unconstrained_shared"][:, :, 2], sib_churn["safe_fork_tr"][:, :, 2], margin=0.0
        ),
    }

    # Familywise Holm-Bonferroni correction across the pre-registered primary hypothesis family:
    # (1) K1: AP(Proposed) - AP(Dense+BM25-L2LogReg) > +0.020
    # (2) K2: min(p_AP_vs_Naive, p_ECE_vs_Naive) (or Holm across primary tests)
    # (3) K3: AP(Proposed) - AP(LLooM-Rewrite) > -0.020
    holm_family = holm_bonferroni({
        "K1_vs_dense_bm25_l2logreg_margin_0.02": primary_tests["K1_vs_dense_bm25_l2logreg_margin_0.02"]["p_onesided"],
        "K2_cov_cmi_vs_naive_best_of_ap_or_ece": min(
            1.0,
            2.0 * min(
                primary_tests["K2a_ap_vs_naive_rocchio_marg_mi"]["p_onesided"],
                primary_tests["K2b_ece_reduction_vs_naive_rocchio_marg_mi"]["p_onesided"],
            ),
        ),
        "K3_noninferiority_vs_lloom_margin_neg0.02": primary_tests["K3_noninferiority_vs_lloom_margin_neg0.02"]["p_onesided"],
    })

    # Speedup & churn ratios vs LLooM at Round 3
    prop_r3_ms = float(update_ms_mat["proposed_sys1_cov_cmi"][:, :, 3].mean())
    lloom_r3_ms = float(update_ms_mat["lloom_rewrite"][:, :, 3].mean())
    interactive_speedup_vs_lloom = lloom_r3_ms / max(prop_r3_ms, 1e-4)

    return {
        "split": eval_split,
        "num_topics": n_topics_total,
        "num_seeds": len(SEEDS),
        "learning_curves": learning_curves,
        "by_corpus_round3": by_corpus_r3,
        "per_topic_round3": per_topic_r3,
        "partition_f1_raw": partition_f1,
        "intra_macro_f1_raw": intra_macro_f1,
        "collateral_surgery": collateral_summary,
        "primary_tests_round3": primary_tests,
        "holm_adjusted_p_primary": holm_family,
        "timing_breakdown": timing_breakdown,
        "interactive_round3_latency_ms": {
            "proposed_sys1_cov_cmi": prop_r3_ms,
            "lloom_rewrite": lloom_r3_ms,
            "speedup_factor_interactive": interactive_speedup_vs_lloom,
        },
        "active_predicate_counts_mean_by_round": {
            k: [float(v[:, :, r].mean()) for r in ROUNDS] for k, v in active_cnt_mat.items()
        },
    }
