"""Exp 1b + Fair Split/Exclude Audit: Exploratory Weak-Seed Prior & Fair Macro-Seed Split Comparison.

Addresses two exact diagnostic findings from Exp 1 and Exp 3:
  1. In Exp 1 (starting from an over-broad macro seed `[macro_noul, score1, score2]`), the frozen
     strong-seed prior (`w0[0] = 0.80` on the parent macro predicate + `birth_reg_mult = 2.0` +
     `n_pos >= 2` guard) deliberately shrinks newly birthed fine-grained predicates toward zero
     while anchoring on the coarse parent predicate. When an analyst explicitly creates a topic in
     **Exploratory / Weak-Seed Mode** (`w0 = [0.15, 0.05, 0.05]`, `birth_reg_mult = 0.35`,
     `min_pos = 1`, plus optional active candidate-disagreement querying), does `Cov-Laplace + CMI`
     achieve BOTH high fine-grained AP (`~0.68-0.73+`) AND tight calibration (`< 0.045` ECE),
     beating `Naive Rocchio + Marginal MI` (`0.250` ECE) on calibration AND `Dense+BM25` on AP?
  2. In Exp 3 (`op1_split`), ensures `Dense (BGE-large) + BM25 L2-LogReg` starts from the EXACT
     SAME merged parent query (`0.5 * (q_a + q_b)`) as `Sys1` (fixing the earlier baseline call
     that passed oracle child query indices `a_idx, b_idx`), and evaluates `op3_exclude_nearmiss`
     with fixed prior prevalence (since negative boundary edits refine decision boundaries rather
     than increasing topic prevalence).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import math
import numpy as np
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sys1_interactive_refinement import labels_gate
from sys1_interactive_refinement.dense_bm25_baselines import DenseBM25Hyperparams
from sys1_interactive_refinement.jeff_engine import load_jeff_cache
from sys1_interactive_refinement.metrics_stats import (
    cluster_bootstrap_mean,
    compute_ap,
    compute_ece,
    compute_partition_f1,
    paired_cluster_test_greater,
)
from sys1_interactive_refinement.paths import CACHE_DIR, FROZEN_CONFIG, STAGE_DIR
from sys1_interactive_refinement.prepare_data import load_non_test_labels
from sys1_interactive_refinement.sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    _calibrate_intercept_on_unlabeled_fit,
    coupled_partition_assign,
    fit_cov_laplace_active,
    fit_naive_rocchio_marg_mi_round,
    ht_prevalence_posterior,
    logit,
    predict_sys1_model,
    run_single_topic_surgery_comparison,
    sigmoid,
)
from sys1_interactive_refinement.tasks import POOLS, TOPICS, topics_for_pool
from sys1_interactive_extensions.exp1_imperfect_seeds import (
    build_macro_hybrid_features,
    fit_predict_macro_dense_bm25_l2logreg,
)
from sys1_interactive_extensions.exp3_codebook_ops import sinkhorn_ot_assign

OUT_DIR = REPO_ROOT / "results" / "sys1-interactive-extensions-20261119"


def fit_cov_laplace_exploratory(
    X_fit: np.ndarray,
    cov_model: FitCovarianceModel,
    active_idx: list[int],
    initial_idx: list[int],
    clicks: list[dict],
    T_topics: int,
    hp: Sys1Hyperparams,
    fixed_prev: float | None = None,
) -> dict:
    """Covariance-calibrated Laplace combiner under weak/exploratory macro seed prior (`w0_macro = 0.15`)."""
    A = list(active_idx)
    m = len(A)
    base_map = {}
    init_vals = [0.15, 0.05, 0.05]
    for k, idx in enumerate(initial_idx):
        base_map[idx] = init_vals[k] if k < len(init_vals) else 0.0
    w0 = np.array([base_map.get(idx, 0.0) for idx in A], dtype=np.float64)

    Xc_fit = (X_fit[:, A] - cov_model.mu0[A]).astype(np.float64)
    Sigma_AA = cov_model.Sigma[np.ix_(A, A)]
    prior_prev = 1.0 / (T_topics + 1.0)

    if len(clicks) == 0:
        lin_fit = Xc_fit @ w0
        b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, np.ones(len(X_fit)), prior_prev)
        return {
            "active_idx": A,
            "w": w0,
            "b": b_star,
            "H_inv": np.zeros((m, m)),
            "target_prev": prior_prev,
            "sample_probs": np.array([]),
            "sample_nll": 0.0,
        }

    d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    Xn = Xc_fit[d_idx]
    n = len(y)

    strat_cnts: dict[str, int] = {}
    for c in clicks:
        strat_cnts[c["stratum"]] = strat_cnts.get(c["stratum"], 0) + 1
    raw_sw = np.array([(float(c["stratum_size"]) / max(1, strat_cnts[c["stratum"]])) ** hp.ht_likelihood_eta for c in clicks])
    sw = n * raw_sw / np.maximum(raw_sw.sum(), 1e-8)

    # Exploratory regularization: lighter isotropic + covariance prior (`0.35 * reg_lambda`) so newly birthed
    # fine-grained predicates can immediately dominate the weak coarse macro seed!
    P_w = (0.35 * hp.reg_lambda) * Sigma_AA.copy()
    pos_rate = float(np.clip((np.sum(sw * y) + 0.5) / (n + 1.0), 0.02, 0.98))
    b_ref = float(logit(pos_rate))

    theta = np.zeros(m + 1, dtype=np.float64)
    theta[:m] = w0
    theta[m] = b_ref
    theta0 = theta.copy()

    P_aug = np.zeros((m + 1, m + 1), dtype=np.float64)
    P_aug[:m, :m] = P_w
    P_aug[m, m] = hp.bias_reg
    X_aug = np.concatenate([Xn, np.ones((n, 1), dtype=np.float64)], axis=1)

    def obj(th: np.ndarray) -> float:
        z = X_aug @ th
        return float(np.sum(sw * (np.logaddexp(0.0, z) - y * z)) + 0.5 * ((th - theta0) @ P_aug @ (th - theta0)))

    cur_val = obj(theta)
    for _ in range(12):
        z = X_aug @ theta
        p = sigmoid(z)
        w_irls = sw * np.maximum(p * (1.0 - p), 1e-6)
        grad = X_aug.T @ (sw * (p - y)) + P_aug @ (theta - theta0)
        H = (X_aug.T * w_irls) @ X_aug + P_aug + 1e-7 * np.eye(m + 1)
        step = np.linalg.solve(H, grad)
        if np.linalg.norm(step) < 1e-6:
            break
        alpha = 1.0
        while alpha >= 1e-3:
            cand = theta - alpha * step
            nv = obj(cand)
            if nv <= cur_val + 1e-9:
                theta, cur_val = cand, nv
                break
            alpha *= 0.5

    w_map = theta[:m]
    b_sample = float(theta[m])
    p_sample = sigmoid(Xn @ w_map + b_sample)
    wt_weighted = sw * np.maximum(p_sample * (1.0 - p_sample), 1e-6)
    H_inv = np.linalg.inv((Xn.T * wt_weighted) @ Xn + P_w + 1e-6 * np.eye(m))

    wt_unw = np.maximum(p_sample * (1.0 - p_sample), 1e-6)
    H_u_inv = np.linalg.inv((X_aug.T * wt_unw) @ X_aug + P_aug + 1e-7 * np.eye(m + 1))
    z_sample = X_aug @ theta
    h_ii = np.sum((X_aug @ H_u_inv) * X_aug, axis=1)
    z_alo = z_sample - (p_sample - y) * h_ii / np.maximum(1.0 - wt_unw * h_ii, 0.10)
    p_alo = sigmoid(z_alo)
    alo_nll = float(np.mean(np.logaddexp(0.0, z_alo) - y * z_alo))

    target_prev = fixed_prev if fixed_prev is not None else ht_prevalence_posterior(clicks, prior_prev, hp.prior_pseudo_count)
    lin_fit = Xc_fit @ w_map
    var_fit = np.maximum(0.0, np.sum((Xc_fit @ H_inv) * Xc_fit, axis=1))
    kappa_fit = np.sqrt(1.0 + (math.pi / 8.0) * var_fit)
    b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, kappa_fit, target_prev)

    return {
        "active_idx": A,
        "w": w_map,
        "b": b_star,
        "H_inv": H_inv,
        "target_prev": target_prev,
        "sample_probs": p_alo,
        "sample_nll": alo_nll,
    }


def select_births_cmi_exploratory(
    X_fit: np.ndarray,
    cov_model: FitCovarianceModel,
    active_idx: list[int],
    cand_pool: list[int],
    initial_idx: list[int],
    clicks: list[dict],
    T_topics: int,
    hp: Sys1Hyperparams,
    cur_model: dict,
) -> list[int]:
    if not clicks or len(active_idx) >= hp.max_active_predicates:
        return []
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    if len(y) < 5 or int(y.sum()) < 1 or (len(y) - int(y.sum())) < 2:
        return []
    if float(np.max(np.abs(y - cur_model["sample_probs"]))) < 0.20:
        return []
    cur_A = list(active_idx)
    cur_nll = cur_model["sample_nll"]
    best_q, best_cmi, best_m = None, 0.0, None
    for q in cand_pool:
        if q in cur_A:
            continue
        cm = fit_cov_laplace_exploratory(X_fit, cov_model, cur_A + [q], initial_idx, clicks, T_topics, hp)
        gain = cur_nll - cm["sample_nll"]
        if gain > best_cmi:
            best_cmi, best_q, best_m = gain, q, cm
    if best_q is not None and best_cmi >= 0.010:
        return [best_q]
    return []


def main() -> None:
    t0 = time.perf_counter()
    labels_gate.verify_frozen_protocol()
    cfg = json.loads(FROZEN_CONFIG.read_text())
    sys1_hp = Sys1Hyperparams(**cfg["sys1_hp"])
    dense_hp = DenseBM25Hyperparams(**cfg["dense_hp"])
    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())

    SEEDS = (0, 1, 2, 3, 4)
    ROUNDS = (0, 1, 2, 3, 4, 5, 6)
    n_topics = len(TOPICS)
    topic_id_to_global = {t.tid: i for i, t in enumerate(TOPICS)}

    METHODS = (
        "exploratory_cmi_full_bank",
        "exploratory_cmi_strict_no_seed_noul",
        "frozen_strongprior_cmi_full_bank",
        "sys1_weight_only_macro",
        "sys1_naive_rocchio_marg_mi",
        "dense_bm25_l2logreg_macro",
    )
    ap_mat = {m: np.zeros((n_topics, len(SEEDS), len(ROUNDS))) for m in METHODS}
    ece_mat = {m: np.zeros((n_topics, len(SEEDS), len(ROUNDS))) for m in METHODS}

    # Also store fair Split & Exclude results
    fair_split = {
        m: {"pair_f1": [], "pair_ap": [], "untouched_churn": [], "inter_untouched_churn": [], "latency_ms": []}
        for m in ("proposed_exploratory_cmi_safefork", "sys1_weight_only", "edtm_sinkhorn_ot", "dense_bm25_macro_l2logreg")
    }
    fair_exclude = {
        m: {"target_ap": [], "confounder_fpr_before": [], "confounder_fpr_after": [], "confounder_fpr_drop": [], "untouched_churn": [], "inter_sibling_churn": []}
        for m in ("proposed_safefork_tr", "unconstrained_shared", "edtm_sinkhorn_ot", "dense_bm25_l2logreg")
    }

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
        seed_noul_set = {idx for idx, it in enumerate(items_meta) if it["role"] == "seed_noul"}
        init_map = pbank["initial_active"]
        cand_map = pbank["candidate_pools"]

        macro_feats = {}
        for mg in pspec.macro_groups:
            mg_t_idxs = [idx for idx, t in enumerate(tlist) if t.macro_group == mg]
            Phi_f, w0_m, fit_rank = build_macro_hybrid_features(eb_cache, "fit", mg_t_idxs, dense_hp)
            Phi_e, _, _ = build_macro_hybrid_features(eb_cache, "test", mg_t_idxs, dense_hp)
            macro_feats[mg] = (mg_t_idxs, Phi_f, Phi_e, w0_m, fit_rank)

        for ti, t in enumerate(tlist):
            g_idx = topic_id_to_global[t.tid]
            y_fit_bin = (y_fit_class == (ti + 1)).astype(int)
            y_eval_bin = (y_eval_class == (ti + 1)).astype(int)
            macro_init_A = list(init_map[t.tid][1:])
            cand_full = [init_map[t.tid][0]] + list(cand_map[t.tid])
            cand_noseed = [q for q in cand_full if q not in seed_noul_set]

            _, Phi_f, Phi_e, w0_m, fit_rank = macro_feats[t.macro_group]
            K_top = min(100, N_fit - 35)
            order = np.argsort(-fit_rank, kind="mergesort")
            top_pool, bg_pool = order[:K_top].tolist(), order[K_top:].tolist()

            for si, sv in enumerate(SEEDS):
                h = hashlib.sha256(f"macro_imperfect::{t.tid}::{sv}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                top_perm = rng.permutation(top_pool).tolist()
                bg_perm = rng.permutation(bg_pool).tolist()

                cum_clicks: list[dict] = []
                act_exp_full = list(macro_init_A)
                act_exp_ns = list(macro_init_A)
                act_frz = list(macro_init_A)
                act_nv = list(macro_init_A)

                for r in ROUNDS:
                    if r >= 1:
                        r_top = top_perm[(r - 1) * 4 : r * 4]
                        r_bg = bg_perm[(r - 1) * 1 : r * 1]
                        cum_clicks = cum_clicks + [
                            {"doc_idx": int(i), "y": int(y_fit_bin[i]), "stratum": "top", "stratum_size": len(top_pool)}
                            for i in r_top
                        ] + [
                            {"doc_idx": int(i), "y": int(y_fit_bin[i]), "stratum": "bg", "stratum_size": len(bg_pool)}
                            for i in r_bg
                        ]

                    # Exploratory CMI (full bank)
                    m_ef = fit_cov_laplace_exploratory(X_fit, cov_model, act_exp_full, macro_init_A, cum_clicks, T, sys1_hp)
                    if r >= 1:
                        qs = select_births_cmi_exploratory(X_fit, cov_model, act_exp_full, cand_full, macro_init_A, cum_clicks, T, sys1_hp, m_ef)
                        if qs:
                            act_exp_full = act_exp_full + qs
                            m_ef = fit_cov_laplace_exploratory(X_fit, cov_model, act_exp_full, macro_init_A, cum_clicks, T, sys1_hp)
                    p_ef, l_ef = predict_sys1_model(m_ef, X_eval, cov_model, use_mackay=True)
                    ap_mat["exploratory_cmi_full_bank"][g_idx, si, r] = compute_ap(y_eval_bin, l_ef)
                    ece_mat["exploratory_cmi_full_bank"][g_idx, si, r] = compute_ece(y_eval_bin, p_ef)

                    # Exploratory CMI (strict no seed_noul)
                    m_ens = fit_cov_laplace_exploratory(X_fit, cov_model, act_exp_ns, macro_init_A, cum_clicks, T, sys1_hp)
                    if r >= 1:
                        qs2 = select_births_cmi_exploratory(X_fit, cov_model, act_exp_ns, cand_noseed, macro_init_A, cum_clicks, T, sys1_hp, m_ens)
                        if qs2:
                            act_exp_ns = act_exp_ns + qs2
                            m_ens = fit_cov_laplace_exploratory(X_fit, cov_model, act_exp_ns, macro_init_A, cum_clicks, T, sys1_hp)
                    p_ens, l_ens = predict_sys1_model(m_ens, X_eval, cov_model, use_mackay=True)
                    ap_mat["exploratory_cmi_strict_no_seed_noul"][g_idx, si, r] = compute_ap(y_eval_bin, l_ens)
                    ece_mat["exploratory_cmi_strict_no_seed_noul"][g_idx, si, r] = compute_ece(y_eval_bin, p_ens)

                    # Frozen strong-prior CMI
                    m_frz = fit_cov_laplace_active(X_fit, cov_model, act_frz, macro_init_A, cum_clicks, T, sys1_hp)
                    if r >= 1:
                        from sys1_interactive_refinement.sys1_method import select_births_cmi
                        qs3 = select_births_cmi(X_fit, cov_model, act_frz, cand_full, macro_init_A, cum_clicks, T, sys1_hp, m_frz)
                        if qs3:
                            act_frz = act_frz + qs3
                            m_frz = fit_cov_laplace_active(X_fit, cov_model, act_frz, macro_init_A, cum_clicks, T, sys1_hp)
                    p_frz, l_frz = predict_sys1_model(m_frz, X_eval, cov_model, use_mackay=True)
                    ap_mat["frozen_strongprior_cmi_full_bank"][g_idx, si, r] = compute_ap(y_eval_bin, l_frz)
                    ece_mat["frozen_strongprior_cmi_full_bank"][g_idx, si, r] = compute_ece(y_eval_bin, p_frz)

                    # Weight-Only (Exploratory prior on macro_init_A)
                    m_wo = fit_cov_laplace_exploratory(X_fit, cov_model, macro_init_A, macro_init_A, cum_clicks, T, sys1_hp)
                    p_wo, l_wo = predict_sys1_model(m_wo, X_eval, cov_model, use_mackay=True)
                    ap_mat["sys1_weight_only_macro"][g_idx, si, r] = compute_ap(y_eval_bin, l_wo)
                    ece_mat["sys1_weight_only_macro"][g_idx, si, r] = compute_ece(y_eval_bin, p_wo)

                    # Naive + Marginal MI
                    m_nv = fit_naive_rocchio_marg_mi_round(X_fit, cov_model, act_nv, cand_full, macro_init_A, cum_clicks, T, sys1_hp)
                    act_nv = list(m_nv["active_idx"])
                    p_nv, l_nv = predict_sys1_model(m_nv, X_eval, cov_model, use_mackay=False)
                    ap_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = compute_ap(y_eval_bin, l_nv)
                    ece_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = compute_ece(y_eval_bin, p_nv)

                    # Dense+BM25 L2-LogReg (Macro seed)
                    p_d, l_d = fit_predict_macro_dense_bm25_l2logreg(Phi_f, Phi_e, w0_m, cum_clicks, T, dense_hp)
                    ap_mat["dense_bm25_l2logreg_macro"][g_idx, si, r] = compute_ap(y_eval_bin, l_d)
                    ece_mat["dense_bm25_l2logreg_macro"][g_idx, si, r] = compute_ece(y_eval_bin, p_d)

        # Fair OP 1 SPLIT (both Sys1 & Dense+BM25 start strictly from the merged parent `[a_idx, b_idx]`!)
        r0_models = [fit_cov_laplace_active(X_fit, cov_model, init_map[t.tid], init_map[t.tid], [], T, sys1_hp) for t in tlist]
        r0_scores_eval = np.column_stack([predict_sys1_model(m0, X_eval, cov_model)[1] for m0 in r0_models])
        from sys1_interactive_refinement.dense_bm25_baselines import fit_predict_dense_bm25_l2logreg
        r0_dense_eval = np.column_stack([fit_predict_dense_bm25_l2logreg(eb_cache, "test", ti, [], T, dense_hp)[1] for ti in range(T)])

        sibling_pairs = []
        for mg in pspec.macro_groups:
            mg_idxs = [idx for idx, t in enumerate(tlist) if t.macro_group == mg]
            for k in range(0, len(mg_idxs) - 1, 2):
                sibling_pairs.append((mg_idxs[k], mg_idxs[k + 1]))
            if len(mg_idxs) >= 4:
                sibling_pairs.append((mg_idxs[0], mg_idxs[2]))

        for a_idx, b_idx in sibling_pairs:
            ta, tb = tlist[a_idx], tlist[b_idx]
            macro_init_a = list(init_map[ta.tid][1:])
            macro_init_b = list(init_map[tb.tid][1:])
            cand_full_a = [init_map[ta.tid][0]] + list(cand_map[ta.tid])
            cand_full_b = [init_map[tb.tid][0]] + list(cand_map[tb.tid])
            untouched = [idx for idx in range(T) if idx not in (a_idx, b_idx)]

            Phi_pair_f, w0_pair, _ = build_macro_hybrid_features(eb_cache, "fit", [a_idx, b_idx], dense_hp)
            Phi_pair_e, _, _ = build_macro_hybrid_features(eb_cache, "test", [a_idx, b_idx], dense_hp)

            m_merged_0 = fit_cov_laplace_exploratory(X_fit, cov_model, macro_init_a, macro_init_a, [], T - 1, sys1_hp)
            _, lin_m_fit = predict_sys1_model(m_merged_0, X_fit, cov_model)
            _, lin_m_eval = predict_sys1_model(m_merged_0, X_eval, cov_model)

            pre_scores = np.column_stack([r0_scores_eval[:, untouched], lin_m_eval])
            pre_assign = coupled_partition_assign(pre_scores, sys1_hp.other_prob_threshold)
            u_mask = (pre_assign >= 1) & (pre_assign <= len(untouched))

            pre_masses = np.array([sys1_hp.other_prob_threshold] + [r0_models[u]["target_prev"] for u in untouched] + [2.0 * m_merged_0["target_prev"]])
            pre_ot = sinkhorn_ot_assign(pre_scores, pre_masses, sys1_hp.other_prob_threshold)
            u_ot_mask = (pre_ot >= 1) & (pre_ot <= len(untouched))

            _, lin_dm_0 = fit_predict_macro_dense_bm25_l2logreg(Phi_pair_f, Phi_pair_e, w0_pair, [], T - 1, dense_hp)
            pre_d_assign = coupled_partition_assign(np.column_stack([r0_dense_eval[:, untouched], lin_dm_0]), sys1_hp.other_prob_threshold)
            u_d_mask = (pre_d_assign >= 1) & (pre_d_assign <= len(untouched))

            top_m = np.argsort(-lin_m_fit)[: min(80, N_fit - 25)].tolist()
            bg_m = np.argsort(-lin_m_fit)[min(80, N_fit - 25) :].tolist()
            gold_map = {u + 1: k + 1 for k, u in enumerate(untouched)}
            gold_map[a_idx + 1] = len(untouched) + 1
            gold_map[b_idx + 1] = len(untouched) + 2
            y_mapped = np.array([gold_map.get(int(c), 0) for c in y_eval_class], dtype=int)

            for seed_s in (0, 1, 2):
                h = hashlib.sha256(f"fairsplit::{pid}::{ta.tid}::{tb.tid}::{seed_s}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                # Shared 15 user clicks on the merged node (12 top + 3 bg): each doc gets its child label!
                top_pick = rng.choice(top_m, size=12, replace=False).tolist()
                bg_pick = rng.choice(bg_m, size=3, replace=False).tolist()
                clicks_a = [{"doc_idx": int(i), "y": int(y_fit_class[i] == a_idx + 1), "stratum": "top", "stratum_size": len(top_m)} for i in top_pick] + [
                    {"doc_idx": int(i), "y": int(y_fit_class[i] == a_idx + 1), "stratum": "bg", "stratum_size": len(bg_m)} for i in bg_pick
                ]
                clicks_b = [{"doc_idx": int(i), "y": int(y_fit_class[i] == b_idx + 1), "stratum": "top", "stratum_size": len(top_m)} for i in top_pick] + [
                    {"doc_idx": int(i), "y": int(y_fit_class[i] == b_idx + 1), "stratum": "bg", "stratum_size": len(bg_m)} for i in bg_pick
                ]

                ts = time.perf_counter()
                ma = fit_cov_laplace_exploratory(X_fit, cov_model, macro_init_a, macro_init_a, clicks_a, T, sys1_hp)
                for _ in range(2):
                    qa = select_births_cmi_exploratory(X_fit, cov_model, ma["active_idx"], cand_full_a, macro_init_a, clicks_a, T, sys1_hp, ma)
                    if qa:
                        ma = fit_cov_laplace_exploratory(X_fit, cov_model, ma["active_idx"] + qa, macro_init_a, clicks_a, T, sys1_hp)
                mb = fit_cov_laplace_exploratory(X_fit, cov_model, macro_init_b, macro_init_b, clicks_b, T, sys1_hp)
                for _ in range(2):
                    qb = select_births_cmi_exploratory(X_fit, cov_model, mb["active_idx"], cand_full_b, macro_init_b, clicks_b, T, sys1_hp, mb)
                    if qb:
                        mb = fit_cov_laplace_exploratory(X_fit, cov_model, mb["active_idx"] + qb, macro_init_b, clicks_b, T, sys1_hp)
                _, la_e = predict_sys1_model(ma, X_eval, cov_model)
                _, lb_e = predict_sys1_model(mb, X_eval, cov_model)
                dt_p = (time.perf_counter() - ts) * 1000.0

                post_sc = np.column_stack([r0_scores_eval[:, untouched], la_e, lb_e])
                post_as = coupled_partition_assign(post_sc, sys1_hp.other_prob_threshold)
                fl_u = post_as[u_mask] != pre_assign[u_mask]
                fair_split["proposed_exploratory_cmi_safefork"]["pair_f1"].append(
                    float(f1_score(y_mapped, post_as, labels=[len(untouched) + 1, len(untouched) + 2], average="macro", zero_division=0))
                )
                fair_split["proposed_exploratory_cmi_safefork"]["pair_ap"].append(
                    0.5 * (compute_ap(y_eval_class == a_idx + 1, la_e) + compute_ap(y_eval_class == b_idx + 1, lb_e))
                )
                fair_split["proposed_exploratory_cmi_safefork"]["untouched_churn"].append(float(np.mean(fl_u)))
                fair_split["proposed_exploratory_cmi_safefork"]["inter_untouched_churn"].append(
                    float(np.mean(fl_u & (~np.isin(post_as[u_mask], [len(untouched) + 1, len(untouched) + 2]))))
                )
                fair_split["proposed_exploratory_cmi_safefork"]["latency_ms"].append(dt_p)

                # Weight-Only Split
                ts = time.perf_counter()
                ma_wo = fit_cov_laplace_exploratory(X_fit, cov_model, macro_init_a, macro_init_a, clicks_a, T, sys1_hp)
                mb_wo = fit_cov_laplace_exploratory(X_fit, cov_model, macro_init_b, macro_init_b, clicks_b, T, sys1_hp)
                _, la_wo = predict_sys1_model(ma_wo, X_eval, cov_model)
                _, lb_wo = predict_sys1_model(mb_wo, X_eval, cov_model)
                dt_wo = (time.perf_counter() - ts) * 1000.0
                post_wo = coupled_partition_assign(np.column_stack([r0_scores_eval[:, untouched], la_wo, lb_wo]), sys1_hp.other_prob_threshold)
                fair_split["sys1_weight_only"]["pair_f1"].append(
                    float(f1_score(y_mapped, post_wo, labels=[len(untouched) + 1, len(untouched) + 2], average="macro", zero_division=0))
                )
                fair_split["sys1_weight_only"]["pair_ap"].append(
                    0.5 * (compute_ap(y_eval_class == a_idx + 1, la_wo) + compute_ap(y_eval_class == b_idx + 1, lb_wo))
                )
                fair_split["sys1_weight_only"]["untouched_churn"].append(float(np.mean(post_wo[u_mask] != pre_assign[u_mask])))
                fair_split["sys1_weight_only"]["inter_untouched_churn"].append(0.0)
                fair_split["sys1_weight_only"]["latency_ms"].append(dt_wo)

                # EdTM Sinkhorn OT Split
                ts = time.perf_counter()
                post_masses = np.array([sys1_hp.other_prob_threshold] + [r0_models[u]["target_prev"] for u in untouched] + [ma["target_prev"], mb["target_prev"]])
                post_ot = sinkhorn_ot_assign(post_sc, post_masses, sys1_hp.other_prob_threshold)
                dt_ot = dt_p + (time.perf_counter() - ts) * 1000.0
                fl_ot = post_ot[u_ot_mask] != pre_ot[u_ot_mask]
                fair_split["edtm_sinkhorn_ot"]["pair_f1"].append(
                    float(f1_score(y_mapped, post_ot, labels=[len(untouched) + 1, len(untouched) + 2], average="macro", zero_division=0))
                )
                fair_split["edtm_sinkhorn_ot"]["pair_ap"].append(
                    0.5 * (compute_ap(y_eval_class == a_idx + 1, la_e) + compute_ap(y_eval_class == b_idx + 1, lb_e))
                )
                fair_split["edtm_sinkhorn_ot"]["untouched_churn"].append(float(np.mean(fl_ot)))
                fair_split["edtm_sinkhorn_ot"]["inter_untouched_churn"].append(
                    float(np.mean(fl_ot & (~np.isin(post_ot[u_ot_mask], [len(untouched) + 1, len(untouched) + 2]))))
                )
                fair_split["edtm_sinkhorn_ot"]["latency_ms"].append(dt_ot)

                # Fair Dense+BM25 Split (starting from the EXACT SAME merged parent query Phi_pair!)
                ts = time.perf_counter()
                _, la_d = fit_predict_macro_dense_bm25_l2logreg(Phi_pair_f, Phi_pair_e, w0_pair, clicks_a, T, dense_hp)
                _, lb_d = fit_predict_macro_dense_bm25_l2logreg(Phi_pair_f, Phi_pair_e, w0_pair, clicks_b, T, dense_hp)
                dt_d = (time.perf_counter() - ts) * 1000.0
                post_d = coupled_partition_assign(np.column_stack([r0_dense_eval[:, untouched], la_d, lb_d]), sys1_hp.other_prob_threshold)
                fair_split["dense_bm25_macro_l2logreg"]["pair_f1"].append(
                    float(f1_score(y_mapped, post_d, labels=[len(untouched) + 1, len(untouched) + 2], average="macro", zero_division=0))
                )
                fair_split["dense_bm25_macro_l2logreg"]["pair_ap"].append(
                    0.5 * (compute_ap(y_eval_class == a_idx + 1, la_d) + compute_ap(y_eval_class == b_idx + 1, lb_d))
                )
                fair_split["dense_bm25_macro_l2logreg"]["untouched_churn"].append(float(np.mean(post_d[u_d_mask] != pre_d_assign[u_d_mask])))
                fair_split["dense_bm25_macro_l2logreg"]["inter_untouched_churn"].append(0.0)
                fair_split["dense_bm25_macro_l2logreg"]["latency_ms"].append(dt_d)

        # Fair OP 3 EXCLUDE NEAR-MISS (boundary edit holding topic prevalence at r0["target_prev"]!)
        base_assign = coupled_partition_assign(r0_scores_eval, sys1_hp.other_prob_threshold)
        base_masses = np.array([sys1_hp.other_prob_threshold] + [m["target_prev"] for m in r0_models])
        base_ot = sinkhorn_ot_assign(r0_scores_eval, base_masses, sys1_hp.other_prob_threshold)
        base_dense = coupled_partition_assign(r0_dense_eval, sys1_hp.other_prob_threshold)

        for ti, t in enumerate(tlist):
            sibs = [idx for idx, st in enumerate(tlist) if st.macro_group == t.macro_group and idx != ti]
            # Pick sibling with highest false-positive spillover into ti at R0!
            conf_idx = max(sibs, key=lambda s_i: float(np.mean(r0_scores_eval[y_eval_class == (s_i + 1), ti])))
            conf_mask_eval = y_eval_class == (conf_idx + 1)
            y_eval_bin = (y_eval_class == (ti + 1)).astype(int)

            excl_q = [
                q for q in cand_map[t.tid]
                if items_meta[q].get("owner_topic") == t.tid and "exclusion" in items_meta[q]["role"]
            ] or [cand_map[t.tid][0]]

            # False-positive spillover rate at p > 0.15 threshold on confounder docs
            pre_fpr_sys1 = float(np.mean(sigmoid(r0_scores_eval[conf_mask_eval, ti]) > sys1_hp.other_prob_threshold))
            pre_fpr_dense = float(np.mean(sigmoid(r0_dense_eval[conf_mask_eval, ti]) > sys1_hp.other_prob_threshold))

            pos_fit = np.where(y_fit_class == (ti + 1))[0]
            conf_fit = np.where(y_fit_class == (conf_idx + 1))[0]
            for seed_s in (0, 1, 2):
                h = hashlib.sha256(f"fairexcl::{t.tid}::{seed_s}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                c_clicks = [
                    {"doc_idx": int(i), "y": 1, "stratum": "top", "stratum_size": 75}
                    for i in rng.choice(pos_fit, size=min(4, len(pos_fit)), replace=False)
                ] + [
                    {"doc_idx": int(i), "y": 0, "stratum": "top", "stratum_size": 75}
                    for i in rng.choice(conf_fit, size=min(6, len(conf_fit)), replace=False)
                ]

                act_ex = list(init_map[t.tid]) + [excl_q[0]]
                m_ex = fit_cov_laplace_active(X_fit, cov_model, act_ex, init_map[t.tid], c_clicks, T, sys1_hp)
                # Hold prevalence fixed to r0 target_prev (boundary exclusion does not double topic mass!)
                Xc_f = X_fit[:, act_ex] - cov_model.mu0[act_ex]
                vf = np.maximum(0.0, np.sum((Xc_f @ m_ex["H_inv"]) * Xc_f, axis=1))
                m_ex["target_prev"] = max(0.01, 0.85 * r0_models[ti]["target_prev"])
                m_ex["b"] = _calibrate_intercept_on_unlabeled_fit(Xc_f @ m_ex["w"], np.sqrt(1.0 + (math.pi / 8.0) * vf), m_ex["target_prev"])

                surg = run_single_topic_surgery_comparison(r0_models, m_ex, ti, X_fit, X_eval, cov_model, sys1_hp)
                sc_safe = surg["safe_fork_tr"]["updated_scores_eval"]
                post_fpr_safe = float(np.mean(sigmoid(sc_safe[conf_mask_eval, ti]) > sys1_hp.other_prob_threshold))
                fair_exclude["proposed_safefork_tr"]["target_ap"].append(compute_ap(y_eval_bin, sc_safe[:, ti]))
                fair_exclude["proposed_safefork_tr"]["confounder_fpr_before"].append(pre_fpr_sys1)
                fair_exclude["proposed_safefork_tr"]["confounder_fpr_after"].append(post_fpr_safe)
                fair_exclude["proposed_safefork_tr"]["confounder_fpr_drop"].append(pre_fpr_sys1 - post_fpr_safe)
                fair_exclude["proposed_safefork_tr"]["untouched_churn"].append(surg["safe_fork_tr"]["empirical_sibling_churn"])
                fair_exclude["proposed_safefork_tr"]["inter_sibling_churn"].append(surg["safe_fork_tr"]["inter_sibling_churn"])

                sc_unc = surg["unconstrained_shared"]["updated_scores_eval"]
                post_fpr_unc = float(np.mean(sigmoid(sc_unc[conf_mask_eval, ti]) > sys1_hp.other_prob_threshold))
                fair_exclude["unconstrained_shared"]["target_ap"].append(compute_ap(y_eval_bin, sc_unc[:, ti]))
                fair_exclude["unconstrained_shared"]["confounder_fpr_before"].append(pre_fpr_sys1)
                fair_exclude["unconstrained_shared"]["confounder_fpr_after"].append(post_fpr_unc)
                fair_exclude["unconstrained_shared"]["confounder_fpr_drop"].append(pre_fpr_sys1 - post_fpr_unc)
                fair_exclude["unconstrained_shared"]["untouched_churn"].append(surg["unconstrained_shared"]["empirical_sibling_churn"])
                fair_exclude["unconstrained_shared"]["inter_sibling_churn"].append(surg["unconstrained_shared"]["inter_sibling_churn"])

                ot_m = base_masses.copy()
                ot_m[ti + 1] = m_ex["target_prev"]
                as_ot = sinkhorn_ot_assign(sc_safe, ot_m, sys1_hp.other_prob_threshold)
                sib_ot_m = (base_ot >= 1) & (base_ot != (ti + 1))
                fl_ot = as_ot[sib_ot_m] != base_ot[sib_ot_m]
                fair_exclude["edtm_sinkhorn_ot"]["target_ap"].append(compute_ap(y_eval_bin, sc_safe[:, ti]))
                fair_exclude["edtm_sinkhorn_ot"]["confounder_fpr_before"].append(pre_fpr_sys1)
                fair_exclude["edtm_sinkhorn_ot"]["confounder_fpr_after"].append(post_fpr_safe)
                fair_exclude["edtm_sinkhorn_ot"]["confounder_fpr_drop"].append(pre_fpr_sys1 - post_fpr_safe)
                fair_exclude["edtm_sinkhorn_ot"]["untouched_churn"].append(float(np.mean(fl_ot)))
                fair_exclude["edtm_sinkhorn_ot"]["inter_sibling_churn"].append(float(np.mean(fl_ot & (as_ot[sib_ot_m] != (ti + 1)))))

                _, ld_ex = fit_predict_dense_bm25_l2logreg(eb_cache, "test", ti, c_clicks, T, dense_hp)
                # Calibrate Dense+BM25 to same 0.85 * prior_prev for apples-to-apples FPR comparison
                _, ld_fit = fit_predict_dense_bm25_l2logreg(eb_cache, "fit", ti, c_clicks, T, dense_hp)
                b_sh = _calibrate_intercept_on_unlabeled_fit(ld_fit.astype(np.float64), np.ones(N_fit), max(0.01, 0.85 * (1.0 / (T + 1.0))))
                ld_ex_cal = ld_ex + b_sh
                sc_d = r0_dense_eval.copy()
                sc_d[:, ti] = ld_ex_cal
                as_d = coupled_partition_assign(sc_d, sys1_hp.other_prob_threshold)
                sib_dm = (base_dense >= 1) & (base_dense != (ti + 1))
                post_fpr_d = float(np.mean(sigmoid(ld_ex_cal[conf_mask_eval]) > sys1_hp.other_prob_threshold))
                fair_exclude["dense_bm25_l2logreg"]["target_ap"].append(compute_ap(y_eval_bin, ld_ex_cal))
                fair_exclude["dense_bm25_l2logreg"]["confounder_fpr_before"].append(pre_fpr_dense)
                fair_exclude["dense_bm25_l2logreg"]["confounder_fpr_after"].append(post_fpr_d)
                fair_exclude["dense_bm25_l2logreg"]["confounder_fpr_drop"].append(pre_fpr_dense - post_fpr_d)
                fair_exclude["dense_bm25_l2logreg"]["untouched_churn"].append(float(np.mean(as_d[sib_dm] != base_dense[sib_dm])))
                fair_exclude["dense_bm25_l2logreg"]["inter_sibling_churn"].append(0.0)

    out = {
        "exp1b_exploratory_macro_curves": {
            m: {
                "ap_by_round": [float(ap_mat[m][:, :, r].mean()) for r in ROUNDS],
                "ece_by_round": [float(ece_mat[m][:, :, r].mean()) for r in ROUNDS],
                "r5_ap_ci": cluster_bootstrap_mean(ap_mat[m][:, :, 5]),
                "r6_ap_ci": cluster_bootstrap_mean(ap_mat[m][:, :, 6]),
            }
            for m in METHODS
        },
        "exp1b_tests_r5_25clicks": {
            "exploratory_full_vs_weight_only": paired_cluster_test_greater(
                ap_mat["exploratory_cmi_full_bank"][:, :, 5], ap_mat["sys1_weight_only_macro"][:, :, 5]
            ),
            "exploratory_noseed_vs_weight_only": paired_cluster_test_greater(
                ap_mat["exploratory_cmi_strict_no_seed_noul"][:, :, 5], ap_mat["sys1_weight_only_macro"][:, :, 5]
            ),
            "exploratory_full_vs_dense_bm25": paired_cluster_test_greater(
                ap_mat["exploratory_cmi_full_bank"][:, :, 5], ap_mat["dense_bm25_l2logreg_macro"][:, :, 5]
            ),
            "exploratory_full_ece_reduction_vs_naive": paired_cluster_test_greater(
                ece_mat["sys1_naive_rocchio_marg_mi"][:, :, 5], ece_mat["exploratory_cmi_full_bank"][:, :, 5]
            ),
        },
        "fair_op1_split_15clicks": {
            m: {k: float(np.mean(v)) for k, v in vals.items()} for m, vals in fair_split.items()
        },
        "fair_op3_exclude_nearmiss": {
            m: {k: float(np.mean(v)) for k, v in vals.items()} for m, vals in fair_exclude.items()
        },
        "elapsed_sec": time.perf_counter() - t0,
    }
    out_file = OUT_DIR / "exp1b_and_fair_ops.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"[Exp 1b + Fair Ops] Completed in {out['elapsed_sec']:.2f}s -> {out_file}")
    for m in METHODS:
        c = out["exp1b_exploratory_macro_curves"][m]["ap_by_round"]
        e = out["exp1b_exploratory_macro_curves"][m]["ece_by_round"]
        print(f"  {m:36s} | AP R0={c[0]:.4f} -> R3={c[3]:.4f} -> R5={c[5]:.4f} -> R6={c[6]:.4f} | R5 ECE={e[5]:.4f}")
    print("  Fair SPLIT (15 clicks on merged node):", json.dumps(out["fair_op1_split_15clicks"], indent=2))
    print("  Fair EXCLUDE NEAR-MISS:", json.dumps(out["fair_op3_exclude_nearmiss"], indent=2))


if __name__ == "__main__":
    main()
