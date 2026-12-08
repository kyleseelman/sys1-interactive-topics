"""Experiment 1 (Fastest): Imperfect / Over-Broad Macro Codebook Seeds & Active CMI Predicate Birth.

Tests the primary follow-up question from the frozen entry-point report:
  When an analyst starts from an over-broad / merged domain seed (e.g., 'Health', 'Energy',
  'Computing', 'Cardiovascular') rather than a clean fine-grained topic definition (so Round-0 AP
  starts around ~0.30 instead of ~0.77), how rapidly does interactive refinement recover the
  fine-grained target concept, and how much leverage comes from Active Conditional-MI Predicate Birth?

Evaluates BOTH:
  - Setting A (`full_bank`): Candidate pool contains all domain predicates (LLM-proposed mechanisms,
    exclusions, paraphrases, rubrics, and subtopic questions).
  - Setting B (`strict_no_seed_noul`): ALL `seed_noul` items are removed from the candidate pool
    entirely, leaving ONLY unlabeled-`fit` LLM-proposed mechanism/exclusion/rubric items.

Zero-leakage compliance:
  - Does NOT modify any file in `entry_points/sys1_interactive_refinement/` or
    `entry_points/results/sys1-interactive-refinement-20261117/`.
  - Uses the exact frozen hyperparameters from `FROZEN_CONFIG.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sys1_interactive_refinement import labels_gate
from sys1_interactive_refinement.dense_bm25_baselines import DenseBM25Hyperparams
from sys1_interactive_refinement.jeff_engine import load_jeff_cache
from sys1_interactive_refinement.llm_baselines import RankSteerHyperparams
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
    select_births_cmi,
    sigmoid,
)
from sys1_interactive_refinement.tasks import POOLS, TOPICS, topics_for_pool

OUT_DIR = REPO_ROOT / "results" / "sys1-interactive-extensions-20261119"
SEEDS = (0, 1, 2, 3, 4)
ROUNDS = (0, 1, 2, 3, 4, 5, 6)  # 0 to 30 clicks (5 clicks/round)
MACRO_TOP_STRATUM = 100


def _zscore_fit(x: np.ndarray, ref_fit: np.ndarray) -> np.ndarray:
    mu = float(np.mean(ref_fit))
    sd = float(np.std(ref_fit))
    return (x - mu) / (sd if sd > 1e-8 else 1.0)


def _seed_int(tag: str, tid: str, seed: int) -> int:
    h = hashlib.sha256(f"{tag}::{tid}::{seed}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def build_macro_hybrid_features(
    eb_cache: dict[str, np.ndarray],
    split: str,
    macro_topic_indices: list[int],
    hp: DenseBM25Hyperparams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build hybrid BGE-large + BM25 feature matrix anchored on the coarse MACRO seed (mean of cluster queries)."""
    fit_dense = eb_cache["fit_dense"]
    fit_lex = eb_cache["fit_lex"]
    q_macro = eb_cache["query_dense"][macro_topic_indices].mean(axis=0)
    q_macro = q_macro / max(float(np.linalg.norm(q_macro)), 1e-8)
    fit_bm25_macro = eb_cache["fit_bm25_q"][:, macro_topic_indices].mean(axis=1)

    sp_dense = eb_cache[f"{split}_dense"]
    sp_lex = eb_cache[f"{split}_lex"]
    sp_bm25_macro = eb_cache[f"{split}_bm25_q"][:, macro_topic_indices].mean(axis=1)

    fit_cos = fit_dense @ q_macro
    sp_cos = sp_dense @ q_macro

    z_cos = _zscore_fit(sp_cos, fit_cos) * hp.query_feat_scale
    z_bm25 = _zscore_fit(sp_bm25_macro, fit_bm25_macro) * hp.query_feat_scale

    Phi = np.concatenate(
        [
            z_cos[:, None].astype(np.float32),
            z_bm25[:, None].astype(np.float32),
            sp_dense.astype(np.float32),
            (sp_lex * hp.lex_scale).astype(np.float32),
        ],
        axis=1,
    )
    D = sp_dense.shape[1]
    V = sp_lex.shape[1]
    w0 = np.zeros(2 + D + V, dtype=np.float64)
    w0[0] = hp.hyb_dense_weight / max(hp.query_feat_scale, 1e-4)
    w0[1] = (1.0 - hp.hyb_dense_weight) / max(hp.query_feat_scale, 1e-4)
    w0[2 : 2 + D] = 0.5 * q_macro.astype(np.float64)

    fit_hyb_rank_score = 0.5 * _zscore_fit(fit_cos, fit_cos) + 0.5 * _zscore_fit(fit_bm25_macro, fit_bm25_macro)
    return Phi, w0, fit_hyb_rank_score


def fit_predict_macro_dense_bm25_l2logreg(
    Phi_fit: np.ndarray,
    Phi_eval: np.ndarray,
    w0: np.ndarray,
    clicks: list[dict],
    T_topics: int,
    hp: DenseBM25Hyperparams,
) -> tuple[np.ndarray, np.ndarray]:
    prior_prev = 1.0 / (T_topics + 1.0)
    ones_fit = np.ones(len(Phi_fit), dtype=np.float64)
    if not clicks:
        lin_fit = (Phi_fit @ w0).astype(np.float64)
        b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, ones_fit, prior_prev)
        lin_eval = b_star + (Phi_eval @ w0).astype(np.float64)
        return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)

    d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    Xn = Phi_fit[d_idx].astype(np.float64)
    n = len(y)
    K = Xn @ Xn.T
    s0_n = Xn @ w0

    if hp.ht_likelihood_eta > 0.0:
        scnts: dict[str, int] = {}
        for c in clicks:
            scnts[c["stratum"]] = scnts.get(c["stratum"], 0) + 1
        rsw = np.array([(float(c["stratum_size"]) / max(1, scnts[c["stratum"]])) ** hp.ht_likelihood_eta for c in clicks])
        sw = n * rsw / np.maximum(rsw.sum(), 1e-8)
    else:
        sw = np.ones(n, dtype=np.float64)

    pos_rate = float(np.clip((np.sum(sw * y) + 0.5) / (n + 1.0), 0.02, 0.98))
    b_ref = float(logit(pos_rate))
    alpha = np.zeros(n, dtype=np.float64)
    b = b_ref
    lam = hp.l2_reg

    def dual_obj(al: np.ndarray, bv: float) -> float:
        z = s0_n + K @ al + bv
        bce = float(np.sum(sw * (np.logaddexp(0.0, z) - y * z)))
        reg = 0.5 * lam * float(al @ K @ al) + 0.5 * hp.bias_reg * (bv - b_ref) ** 2
        return bce + reg

    cur_v = dual_obj(alpha, b)
    for _ in range(15):
        z = s0_n + K @ alpha + b
        p = sigmoid(z)
        wt = sw * np.maximum(p * (1.0 - p), 1e-6)
        r_al = sw * (p - y) + lam * alpha
        g_b = float(np.sum(sw * (p - y)) + hp.bias_reg * (b - b_ref))
        M_mat = np.zeros((n + 1, n + 1), dtype=np.float64)
        M_mat[:n, :n] = (wt[:, None] * K) + lam * np.eye(n)
        M_mat[:n, n] = wt
        M_mat[n, :n] = wt @ K
        M_mat[n, n] = float(np.sum(wt) + hp.bias_reg)
        rhs = np.concatenate([r_al, [g_b]])
        step = np.linalg.solve(M_mat + 1e-9 * np.eye(n + 1), rhs)
        if np.linalg.norm(step) < 1e-7:
            break
        st = 1.0
        while st >= 1e-3:
            al_c = alpha - st * step[:n]
            b_c = b - float(st * step[n])
            nv = dual_obj(al_c, b_c)
            if nv <= cur_v + 1e-9:
                alpha, b, cur_v = al_c, b_c, nv
                break
            st *= 0.5

    w_star = w0 + Xn.T @ alpha
    target_prev = ht_prevalence_posterior(clicks, prior_prev, hp.prior_pseudo_count)
    lin_fit = (Phi_fit @ w0 + Phi_fit @ (Xn.T @ alpha)).astype(np.float64)
    b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, ones_fit, target_prev)
    lin_eval = b_star + (Phi_eval @ w_star).astype(np.float64)
    return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)


def fit_predict_macro_ranksteer(
    z0_fit: np.ndarray,
    z0_eval: np.ndarray,
    H_fit: np.ndarray,
    H_eval: np.ndarray,
    clicks: list[dict],
    T_topics: int,
    hp: RankSteerHyperparams,
) -> tuple[np.ndarray, np.ndarray]:
    """RankSteer initialized from the coarse macro seed (average z0 across macro cluster + activation difference)."""
    prior_prev = 1.0 / (T_topics + 1.0)
    ones_fit = np.ones(len(z0_fit), dtype=np.float64)

    if not clicks:
        b0 = _calibrate_intercept_on_unlabeled_fit(z0_fit, ones_fit, prior_prev)
        lin = b0 + z0_eval
        return sigmoid(lin).astype(np.float32), lin.astype(np.float32)

    d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    pos_m = y > 0.5
    neg_m = ~pos_m
    h_n = H_fit[d_idx]
    h_pos = h_n[pos_m].mean(axis=0) if np.any(pos_m) else np.zeros(H_fit.shape[1], dtype=np.float64)
    h_neg = h_n[neg_m].mean(axis=0) if np.any(neg_m) else np.zeros(H_fit.shape[1], dtype=np.float64)
    v_steer = h_pos - h_neg
    v_norm = float(np.linalg.norm(v_steer))
    if v_norm > 1e-6:
        v_steer = v_steer / v_norm

    s_fit = z0_fit + hp.steer_alpha * (H_fit @ v_steer)
    s_eval = z0_eval + hp.steer_alpha * (H_eval @ v_steer)

    t_prev = ht_prevalence_posterior(clicks, prior_prev, hp.prior_pseudo_count)
    b_star = _calibrate_intercept_on_unlabeled_fit(s_fit, ones_fit, t_prev)
    lin_eval = b_star + s_eval
    return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels_gate.verify_frozen_protocol()
    cfg = json.loads(FROZEN_CONFIG.read_text())
    sys1_hp = Sys1Hyperparams(**cfg["sys1_hp"])
    dense_hp = DenseBM25Hyperparams(**cfg["dense_hp"])
    rs_hp = RankSteerHyperparams(**cfg["ranksteer_hp"])

    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())

    METHODS = (
        "proposed_cmi_full_bank",
        "proposed_cmi_strict_no_seed_noul",
        "sys1_weight_only_macro",
        "sys1_naive_rocchio_marg_mi",
        "dense_bm25_l2logreg_macro",
        "ranksteer_macro",
    )

    n_topics = len(TOPICS)
    n_seeds = len(SEEDS)
    n_rounds = len(ROUNDS)
    topic_id_to_global = {t.tid: i for i, t in enumerate(TOPICS)}

    ap_mat = {m: np.zeros((n_topics, n_seeds, n_rounds), dtype=np.float64) for m in METHODS}
    ece_mat = {m: np.zeros((n_topics, n_seeds, n_rounds), dtype=np.float64) for m in METHODS}
    active_cnt = {
        m: np.zeros((n_topics, n_seeds, n_rounds), dtype=np.float64)
        for m in ("proposed_cmi_full_bank", "proposed_cmi_strict_no_seed_noul", "sys1_weight_only_macro", "sys1_naive_rocchio_marg_mi")
    }
    part_f1: dict[str, dict[str, np.ndarray]] = {m: {} for m in METHODS}
    birthed_roles_log: dict[str, dict[str, int]] = {
        "proposed_cmi_full_bank": {},
        "proposed_cmi_strict_no_seed_noul": {},
    }

    for pid, pspec in POOLS.items():
        tlist = topics_for_pool(pid)
        T = len(tlist)
        fit_lab = load_non_test_labels(pid, "fit")
        eval_lab = labels_gate.load_labels(pid, "test")
        y_fit_class = np.asarray(fit_lab["class_idx"], dtype=int)
        y_eval_class = np.asarray(eval_lab["class_idx"], dtype=int)
        N_fit = len(y_fit_class)
        N_eval = len(y_eval_class)

        eb_npz = np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz")
        eb_cache = {k: eb_npz[k] for k in eb_npz.files}
        X_fit = load_jeff_cache(pid, "fit")["logits"]
        X_eval = load_jeff_cache(pid, "test")["logits"]
        cov_model = FitCovarianceModel(X_fit, shrinkage=sys1_hp.cov_shrinkage, ridge=sys1_hp.cov_ridge)

        rs_fit_npz = np.load(CACHE_DIR / "ranksteer" / f"{pid}_fit.npz")
        rs_eval_npz = np.load(CACHE_DIR / "ranksteer" / f"{pid}_test.npz")
        rs_fit = {k: rs_fit_npz[k] for k in rs_fit_npz.files}
        rs_eval = {k: rs_eval_npz[k] for k in rs_eval_npz.files}

        pbank = banks["pools"][pid]
        items_meta = pbank["items"]
        seed_noul_indices = {idx for idx, it in enumerate(items_meta) if it["role"] == "seed_noul"}

        pool_lin_scores = {m: np.zeros((n_seeds, n_rounds, N_eval, T), dtype=np.float32) for m in METHODS}

        # Prebuild macro hybrid features + macro RankSteer buffers per macro_group
        macro_feats = {}
        for mg in pspec.macro_groups:
            mg_t_idxs = [idx for idx, t in enumerate(tlist) if t.macro_group == mg]
            Phi_f, w0_m, fit_rank = build_macro_hybrid_features(eb_cache, "fit", mg_t_idxs, dense_hp)
            Phi_e, _, _ = build_macro_hybrid_features(eb_cache, "test", mg_t_idxs, dense_hp)
            z0_f_m = rs_fit["z0"][:, mg_t_idxs].mean(axis=1).astype(np.float64)
            z0_e_m = rs_eval["z0"][:, mg_t_idxs].mean(axis=1).astype(np.float64)
            H_f_m = rs_fit["hidden"][:, mg_t_idxs, :].astype(np.float32).mean(axis=1).astype(np.float64)
            H_e_m = rs_eval["hidden"][:, mg_t_idxs, :].astype(np.float32).mean(axis=1).astype(np.float64)
            macro_feats[mg] = (mg_t_idxs, Phi_f, Phi_e, w0_m, fit_rank, z0_f_m, z0_e_m, H_f_m, H_e_m)

        for ti, t in enumerate(tlist):
            g_idx = topic_id_to_global[t.tid]
            y_fit_bin = (y_fit_class == (ti + 1)).astype(int)
            y_eval_bin = (y_eval_class == (ti + 1)).astype(int)

            orig_init = pbank["initial_active"][t.tid]  # [seed_noul, macro_noul, score1, score2]
            orig_cand = pbank["candidate_pools"][t.tid]

            # Over-broad macro seed: drop fine-grained `seed_noul` (orig_init[0])!
            # Topic starts ONLY with [macro_noul, score1, score2]!
            macro_init_A = list(orig_init[1:])
            cand_full = [orig_init[0]] + list(orig_cand)
            cand_no_seed = [q for q in cand_full if q not in seed_noul_indices]

            mg_t_idxs, Phi_f, Phi_e, w0_m, fit_rank, z0_f_m, z0_e_m, H_f_m, H_e_m = macro_feats[t.macro_group]
            K_top = min(MACRO_TOP_STRATUM, N_fit - 35)
            order = np.argsort(-fit_rank, kind="mergesort")
            top_pool = order[:K_top].tolist()
            bg_pool = order[K_top:].tolist()

            for si, seed_val in enumerate(SEEDS):
                rng = np.random.default_rng(_seed_int("macro_imperfect", t.tid, seed_val))
                top_perm = rng.permutation(top_pool).tolist()
                bg_perm = rng.permutation(bg_pool).tolist()

                cum_clicks: list[dict] = []
                act_full = list(macro_init_A)
                act_noseed = list(macro_init_A)
                act_naive = list(macro_init_A)

                for r in ROUNDS:
                    if r >= 1:
                        r_top = top_perm[(r - 1) * 4 : r * 4]
                        r_bg = bg_perm[(r - 1) * 1 : r * 1]
                        new_clicks = [
                            {"doc_idx": int(idx), "y": int(y_fit_bin[int(idx)]), "stratum": "top", "stratum_size": len(top_pool)}
                            for idx in r_top
                        ] + [
                            {"doc_idx": int(idx), "y": int(y_fit_bin[int(idx)]), "stratum": "bg", "stratum_size": len(bg_pool)}
                            for idx in r_bg
                        ]
                        cum_clicks = cum_clicks + new_clicks

                    # 1. Proposed CMI (Full Bank)
                    m_full = fit_cov_laplace_active(X_fit, cov_model, act_full, macro_init_A, cum_clicks, T, sys1_hp)
                    if r >= 1:
                        qs = select_births_cmi(X_fit, cov_model, act_full, cand_full, macro_init_A, cum_clicks, T, sys1_hp, m_full)
                        if qs:
                            for q in qs:
                                rl = items_meta[q]["role"]
                                birthed_roles_log["proposed_cmi_full_bank"][rl] = birthed_roles_log["proposed_cmi_full_bank"].get(rl, 0) + 1
                            act_full = act_full + qs
                            m_full = fit_cov_laplace_active(X_fit, cov_model, act_full, macro_init_A, cum_clicks, T, sys1_hp)
                    p_f, lin_f = predict_sys1_model(m_full, X_eval, cov_model, use_mackay=True)
                    ap_mat["proposed_cmi_full_bank"][g_idx, si, r] = compute_ap(y_eval_bin, lin_f)
                    ece_mat["proposed_cmi_full_bank"][g_idx, si, r] = compute_ece(y_eval_bin, p_f)
                    active_cnt["proposed_cmi_full_bank"][g_idx, si, r] = len(act_full)
                    pool_lin_scores["proposed_cmi_full_bank"][si, r, :, ti] = lin_f

                    # 2. Proposed CMI (Strict No-Seed-Noul Bank: zero access to any topic title predicate!)
                    m_ns = fit_cov_laplace_active(X_fit, cov_model, act_noseed, macro_init_A, cum_clicks, T, sys1_hp)
                    if r >= 1:
                        qs_ns = select_births_cmi(X_fit, cov_model, act_noseed, cand_no_seed, macro_init_A, cum_clicks, T, sys1_hp, m_ns)
                        if qs_ns:
                            for q in qs_ns:
                                rl = items_meta[q]["role"]
                                birthed_roles_log["proposed_cmi_strict_no_seed_noul"][rl] = birthed_roles_log["proposed_cmi_strict_no_seed_noul"].get(rl, 0) + 1
                            act_noseed = act_noseed + qs_ns
                            m_ns = fit_cov_laplace_active(X_fit, cov_model, act_noseed, macro_init_A, cum_clicks, T, sys1_hp)
                    p_ns, lin_ns = predict_sys1_model(m_ns, X_eval, cov_model, use_mackay=True)
                    ap_mat["proposed_cmi_strict_no_seed_noul"][g_idx, si, r] = compute_ap(y_eval_bin, lin_ns)
                    ece_mat["proposed_cmi_strict_no_seed_noul"][g_idx, si, r] = compute_ece(y_eval_bin, p_ns)
                    active_cnt["proposed_cmi_strict_no_seed_noul"][g_idx, si, r] = len(act_noseed)
                    pool_lin_scores["proposed_cmi_strict_no_seed_noul"][si, r, :, ti] = lin_ns

                    # 3. Sys1 Weight-Update-Only (stuck on macro_init_A)
                    m_wo = fit_cov_laplace_active(X_fit, cov_model, macro_init_A, macro_init_A, cum_clicks, T, sys1_hp)
                    p_wo, lin_wo = predict_sys1_model(m_wo, X_eval, cov_model, use_mackay=True)
                    ap_mat["sys1_weight_only_macro"][g_idx, si, r] = compute_ap(y_eval_bin, lin_wo)
                    ece_mat["sys1_weight_only_macro"][g_idx, si, r] = compute_ece(y_eval_bin, p_wo)
                    active_cnt["sys1_weight_only_macro"][g_idx, si, r] = len(macro_init_A)
                    pool_lin_scores["sys1_weight_only_macro"][si, r, :, ti] = lin_wo

                    # 4. Sys1 Naive Rocchio + Marginal MI (Full Bank)
                    m_nv = fit_naive_rocchio_marg_mi_round(X_fit, cov_model, act_naive, cand_full, macro_init_A, cum_clicks, T, sys1_hp)
                    act_naive = list(m_nv["active_idx"])
                    p_nv, lin_nv = predict_sys1_model(m_nv, X_eval, cov_model, use_mackay=False)
                    ap_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = compute_ap(y_eval_bin, lin_nv)
                    ece_mat["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = compute_ece(y_eval_bin, p_nv)
                    active_cnt["sys1_naive_rocchio_marg_mi"][g_idx, si, r] = len(act_naive)
                    pool_lin_scores["sys1_naive_rocchio_marg_mi"][si, r, :, ti] = lin_nv

                    # 5. Dense (BGE-large) + BM25 L2-LogReg (Macro Seed)
                    p_dlr, lin_dlr = fit_predict_macro_dense_bm25_l2logreg(Phi_f, Phi_e, w0_m, cum_clicks, T, dense_hp)
                    ap_mat["dense_bm25_l2logreg_macro"][g_idx, si, r] = compute_ap(y_eval_bin, lin_dlr)
                    ece_mat["dense_bm25_l2logreg_macro"][g_idx, si, r] = compute_ece(y_eval_bin, p_dlr)
                    pool_lin_scores["dense_bm25_l2logreg_macro"][si, r, :, ti] = lin_dlr

                    # 6. RankSteer (Macro Seed)
                    p_rs, lin_rs = fit_predict_macro_ranksteer(z0_f_m, z0_e_m, H_f_m, H_e_m, cum_clicks, T, rs_hp)
                    ap_mat["ranksteer_macro"][g_idx, si, r] = compute_ap(y_eval_bin, lin_rs)
                    ece_mat["ranksteer_macro"][g_idx, si, r] = compute_ece(y_eval_bin, p_rs)
                    pool_lin_scores["ranksteer_macro"][si, r, :, ti] = lin_rs

        for m in METHODS:
            f1_arr = np.zeros((n_seeds, n_rounds), dtype=np.float64)
            for si in range(n_seeds):
                for r in ROUNDS:
                    pred_c = coupled_partition_assign(pool_lin_scores[m][si, r], sys1_hp.other_prob_threshold)
                    f1_arr[si, r] = compute_partition_f1(y_eval_class, pred_c, T)["macro_f1_topics"]
            part_f1[m][pid] = f1_arr

    summary = {
        "experiment": "exp1_imperfect_macro_seeds",
        "num_topics": n_topics,
        "num_seeds": n_seeds,
        "rounds_clicks": [5 * r for r in ROUNDS],
        "curves": {},
        "tests_r3_15clicks": {},
        "tests_r5_25clicks": {},
        "tests_r6_30clicks": {},
        "birthed_roles_counts": birthed_roles_log,
        "elapsed_sec": time.perf_counter() - t_start,
    }

    for m in METHODS:
        summary["curves"][m] = {
            "macro_ap_by_round": [float(ap_mat[m][:, :, r].mean()) for r in ROUNDS],
            "ece_by_round": [float(ece_mat[m][:, :, r].mean()) for r in ROUNDS],
            "partition_f1_by_round": [
                float(np.mean([part_f1[m][pid][:, r].mean() for pid in POOLS])) for r in ROUNDS
            ],
            "r0_ap_ci": cluster_bootstrap_mean(ap_mat[m][:, :, 0]),
            "r3_ap_ci": cluster_bootstrap_mean(ap_mat[m][:, :, 3]),
            "r5_ap_ci": cluster_bootstrap_mean(ap_mat[m][:, :, 5]),
            "r6_ap_ci": cluster_bootstrap_mean(ap_mat[m][:, :, 6]),
            **(
                {"active_predicates_by_round": [float(active_cnt[m][:, :, r].mean()) for r in ROUNDS]}
                if m in active_cnt
                else {}
            ),
        }

    for r_idx, key in ((3, "tests_r3_15clicks"), (5, "tests_r5_25clicks"), (6, "tests_r6_30clicks")):
        summary[key] = {
            "cmi_full_vs_weight_only": paired_cluster_test_greater(
                ap_mat["proposed_cmi_full_bank"][:, :, r_idx], ap_mat["sys1_weight_only_macro"][:, :, r_idx]
            ),
            "cmi_strict_noseed_vs_weight_only": paired_cluster_test_greater(
                ap_mat["proposed_cmi_strict_no_seed_noul"][:, :, r_idx], ap_mat["sys1_weight_only_macro"][:, :, r_idx]
            ),
            "cmi_full_vs_dense_bm25_l2logreg": paired_cluster_test_greater(
                ap_mat["proposed_cmi_full_bank"][:, :, r_idx], ap_mat["dense_bm25_l2logreg_macro"][:, :, r_idx]
            ),
            "cmi_strict_noseed_vs_dense_bm25_l2logreg": paired_cluster_test_greater(
                ap_mat["proposed_cmi_strict_no_seed_noul"][:, :, r_idx], ap_mat["dense_bm25_l2logreg_macro"][:, :, r_idx]
            ),
            "cmi_full_vs_naive_marg_mi": paired_cluster_test_greater(
                ap_mat["proposed_cmi_full_bank"][:, :, r_idx], ap_mat["sys1_naive_rocchio_marg_mi"][:, :, r_idx]
            ),
            "cmi_full_vs_ranksteer": paired_cluster_test_greater(
                ap_mat["proposed_cmi_full_bank"][:, :, r_idx], ap_mat["ranksteer_macro"][:, :, r_idx]
            ),
        }

    out_file = OUT_DIR / "exp1_imperfect_macro_seeds.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"[Exp 1] Completed in {summary['elapsed_sec']:.2f}s -> {out_file}")
    for m in METHODS:
        c = summary["curves"][m]["macro_ap_by_round"]
        f1 = summary["curves"][m]["partition_f1_by_round"]
        ece = summary["curves"][m]["ece_by_round"]
        print(f"  {m:34s} | AP R0={c[0]:.4f} -> R3={c[3]:.4f} -> R5={c[5]:.4f} -> R6={c[6]:.4f} | R5 F1={f1[5]:.4f} | R5 ECE={ece[5]:.4f}")
    print("  [R5 = 25 clicks] CMI(full) vs Weight-Only:", summary["tests_r5_25clicks"]["cmi_full_vs_weight_only"])
    print("  [R5 = 25 clicks] CMI(strict_no_seed) vs Weight-Only:", summary["tests_r5_25clicks"]["cmi_strict_noseed_vs_weight_only"])
    print("  [R5 = 25 clicks] CMI(full) vs Dense+BM25:", summary["tests_r5_25clicks"]["cmi_full_vs_dense_bm25_l2logreg"])
    print("  [R5 = 25 clicks] CMI(strict_no_seed) vs Dense+BM25:", summary["tests_r5_25clicks"]["cmi_strict_noseed_vs_dense_bm25_l2logreg"])


if __name__ == "__main__":
    main()
