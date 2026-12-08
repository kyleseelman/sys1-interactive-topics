"""Experiment 2 (Fast): Human Click Noise & Sibling-Boundary Confusion Robustness Sweep (0% to 30%).

Evaluates robustness of interactive refinement at Round 3 (15 clicks) and Round 5 (25 clicks)
across all 36 topics on held-out `test` under two human annotation noise models:
  1. `symmetric_flip`: Every user click `y_i` flips independently with probability `eta` in
     `{0.00, 0.05, 0.10, 0.15, 0.20, 0.30}`.
  2. `sibling_boundary_confusion`: Realistic asymmetric annotator error (`Smith et al. IUI 2020`,
     `Gu et al. ACL 2026`): true positives suffer `0.5 * eta` false-negative misses, out-of-cluster
     negatives suffer `0.5 * eta` noise, while IN-CLUSTER SIBLING NEAR-MISSES suffer `2.0 * eta`
     false-positive misclicks (up to 60% false positives on sibling confounders at `eta = 0.30`!).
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
from sys1_interactive_refinement.dense_bm25_baselines import (
    DenseBM25Hyperparams,
    build_hybrid_topic_features,
)
from sys1_interactive_refinement.jeff_engine import load_jeff_cache
from sys1_interactive_refinement.llm_baselines import RankSteerHyperparams, fit_predict_ranksteer
from sys1_interactive_refinement.metrics_stats import (
    cluster_bootstrap_mean,
    compute_ap,
    compute_ece,
    paired_cluster_test_greater,
)
from sys1_interactive_refinement.paths import CACHE_DIR, FROZEN_CONFIG, STAGE_DIR
from sys1_interactive_refinement.prepare_data import load_non_test_labels
from sys1_interactive_refinement.sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    _calibrate_intercept_on_unlabeled_fit,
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
NOISE_LEVELS = (0.00, 0.05, 0.10, 0.15, 0.20, 0.30)
CLICK_SEEDS = ("0", "1", "2")
NOISE_DRAWS = (0, 1, 2)  # 3x3 = 9 trajectories per topic per noise level


def _fast_dense_l2logreg(
    Phi_fit: np.ndarray,
    Phi_eval: np.ndarray,
    w0: np.ndarray,
    clicks: list[dict],
    T_topics: int,
    hp: DenseBM25Hyperparams,
) -> tuple[np.ndarray, np.ndarray]:
    prior_prev = 1.0 / (T_topics + 1.0)
    ones_fit = np.ones(len(Phi_fit), dtype=np.float64)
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
        return float(np.sum(sw * (np.logaddexp(0.0, z) - y * z))) + 0.5 * lam * float(al @ K @ al) + 0.5 * hp.bias_reg * (bv - b_ref) ** 2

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
        step = np.linalg.solve(M_mat + 1e-9 * np.eye(n + 1), np.concatenate([r_al, [g_b]]))
        if np.linalg.norm(step) < 1e-7:
            break
        st = 1.0
        while st >= 1e-3:
            al_c, b_c = alpha - st * step[:n], b - float(st * step[n])
            nv = dual_obj(al_c, b_c)
            if nv <= cur_v + 1e-9:
                alpha, b, cur_v = al_c, b_c, nv
                break
            st *= 0.5

    delta_w = Xn.T @ alpha
    target_prev = ht_prevalence_posterior(clicks, prior_prev, hp.prior_pseudo_count)
    lin_fit = (Phi_fit @ w0 + Phi_fit @ delta_w).astype(np.float64)
    b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, ones_fit, target_prev)
    lin_eval = b_star + (Phi_eval @ w0 + Phi_eval @ delta_w).astype(np.float64)
    return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)


def corrupt_clicks(
    clean_rounds: list[list[dict]],
    y_fit_class: np.ndarray,
    sibling_classes: set[int],
    eta: float,
    mode: str,
    rng: np.random.Generator,
) -> list[list[dict]]:
    if eta <= 0.0:
        return [[dict(c) for c in rnd] for rnd in clean_rounds]
    out_rounds = []
    for rnd in clean_rounds:
        nr = []
        for c in rnd:
            nc = dict(c)
            y_orig = int(c["y"])
            doc_cls = int(y_fit_class[int(c["doc_idx"])])
            if mode == "symmetric_flip":
                p_flip = eta
            else:
                if y_orig == 1:
                    p_flip = 0.5 * eta
                elif doc_cls in sibling_classes:
                    p_flip = min(0.65, 2.0 * eta)
                else:
                    p_flip = 0.5 * eta
            if rng.random() < p_flip:
                nc["y"] = 1 - y_orig
            nr.append(nc)
        out_rounds.append(nr)
    return out_rounds


def main() -> None:
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels_gate.verify_frozen_protocol()
    cfg = json.loads(FROZEN_CONFIG.read_text())
    sys1_hp = Sys1Hyperparams(**cfg["sys1_hp"])
    dense_hp = DenseBM25Hyperparams(**cfg["dense_hp"])
    rs_hp = RankSteerHyperparams(**cfg["ranksteer_hp"])

    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())
    clicks_all = json.loads((STAGE_DIR / "feedback_clicks.json").read_text())

    METHODS = (
        "proposed_sys1_cov_cmi",
        "sys1_weight_only_nobirth",
        "sys1_naive_rocchio_marg_mi",
        "dense_bm25_l2logreg",
        "ranksteer_llm",
    )
    MODES = ("symmetric_flip", "sibling_boundary_confusion")
    n_topics = len(TOPICS)
    n_traj = len(CLICK_SEEDS) * len(NOISE_DRAWS)
    topic_id_to_global = {t.tid: i for i, t in enumerate(TOPICS)}

    results_by_mode = {}
    for mode in MODES:
        ap_r3 = {m: np.zeros((n_topics, n_traj, len(NOISE_LEVELS)), dtype=np.float64) for m in METHODS}
        ece_r3 = {m: np.zeros((n_topics, n_traj, len(NOISE_LEVELS)), dtype=np.float64) for m in METHODS}
        ap_r5 = {m: np.zeros((n_topics, n_traj, len(NOISE_LEVELS)), dtype=np.float64) for m in METHODS}

        for pid in POOLS:
            tlist = topics_for_pool(pid)
            T = len(tlist)
            fit_lab = load_non_test_labels(pid, "fit")
            eval_lab = labels_gate.load_labels(pid, "test")
            y_fit_class = np.asarray(fit_lab["class_idx"], dtype=int)
            y_eval_class = np.asarray(eval_lab["class_idx"], dtype=int)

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

            for ti, t in enumerate(tlist):
                g_idx = topic_id_to_global[t.tid]
                y_eval_bin = (y_eval_class == (ti + 1)).astype(int)
                init_A = pbank["initial_active"][t.tid]
                cand_P = pbank["candidate_pools"][t.tid]
                sib_classes = {
                    idx + 1 for idx, st in enumerate(tlist) if st.macro_group == t.macro_group and idx != ti
                }
                Phi_f, w0_t = build_hybrid_topic_features(eb_cache, "fit", ti, dense_hp)
                Phi_e, _ = build_hybrid_topic_features(eb_cache, "test", ti, dense_hp)

                for ni, eta in enumerate(NOISE_LEVELS):
                    traj_i = 0
                    for cs in CLICK_SEEDS:
                        clean_rounds = clicks_all[t.tid]["seeds"][cs]["rounds"]
                        for nd in NOISE_DRAWS:
                            h = hashlib.sha256(f"noise::{mode}::{t.tid}::{cs}::{nd}::{eta:.2f}".encode()).digest()
                            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                            noisy_rounds = corrupt_clicks(clean_rounds, y_fit_class, sib_classes, eta, mode, rng)

                            cum_clicks: list[dict] = []
                            act_prop = list(init_A)
                            act_naive = list(init_A)

                            for r in range(1, 6):
                                cum_clicks = cum_clicks + noisy_rounds[r - 1]
                                m_cur = fit_cov_laplace_active(X_fit, cov_model, act_prop, init_A, cum_clicks, T, sys1_hp)
                                qs = select_births_cmi(X_fit, cov_model, act_prop, cand_P, init_A, cum_clicks, T, sys1_hp, m_cur)
                                if qs:
                                    act_prop = act_prop + qs
                                    m_cur = fit_cov_laplace_active(X_fit, cov_model, act_prop, init_A, cum_clicks, T, sys1_hp)

                                m_nv = fit_naive_rocchio_marg_mi_round(X_fit, cov_model, act_naive, cand_P, init_A, cum_clicks, T, sys1_hp)
                                act_naive = list(m_nv["active_idx"])

                                if r in (3, 5):
                                    p_pr, l_pr = predict_sys1_model(m_cur, X_eval, cov_model, use_mackay=True)
                                    m_wo = fit_cov_laplace_active(X_fit, cov_model, init_A, init_A, cum_clicks, T, sys1_hp)
                                    p_wo, l_wo = predict_sys1_model(m_wo, X_eval, cov_model, use_mackay=True)
                                    p_nv, l_nv = predict_sys1_model(m_nv, X_eval, cov_model, use_mackay=False)
                                    p_dlr, l_dlr = _fast_dense_l2logreg(Phi_f, Phi_e, w0_t, cum_clicks, T, dense_hp)
                                    p_rs, l_rs = fit_predict_ranksteer(rs_fit, rs_eval, ti, cum_clicks, T, rs_hp)

                                    target_ap = ap_r3 if r == 3 else ap_r5
                                    target_ap["proposed_sys1_cov_cmi"][g_idx, traj_i, ni] = compute_ap(y_eval_bin, l_pr)
                                    target_ap["sys1_weight_only_nobirth"][g_idx, traj_i, ni] = compute_ap(y_eval_bin, l_wo)
                                    target_ap["sys1_naive_rocchio_marg_mi"][g_idx, traj_i, ni] = compute_ap(y_eval_bin, l_nv)
                                    target_ap["dense_bm25_l2logreg"][g_idx, traj_i, ni] = compute_ap(y_eval_bin, l_dlr)
                                    target_ap["ranksteer_llm"][g_idx, traj_i, ni] = compute_ap(y_eval_bin, l_rs)

                                    if r == 3:
                                        ece_r3["proposed_sys1_cov_cmi"][g_idx, traj_i, ni] = compute_ece(y_eval_bin, p_pr)
                                        ece_r3["sys1_weight_only_nobirth"][g_idx, traj_i, ni] = compute_ece(y_eval_bin, p_wo)
                                        ece_r3["sys1_naive_rocchio_marg_mi"][g_idx, traj_i, ni] = compute_ece(y_eval_bin, p_nv)
                                        ece_r3["dense_bm25_l2logreg"][g_idx, traj_i, ni] = compute_ece(y_eval_bin, p_dlr)
                                        ece_r3["ranksteer_llm"][g_idx, traj_i, ni] = compute_ece(y_eval_bin, p_rs)
                            traj_i += 1

        mode_summary = {
            "noise_levels": list(NOISE_LEVELS),
            "r3_macro_ap": {m: [float(ap_r3[m][:, :, ni].mean()) for ni in range(len(NOISE_LEVELS))] for m in METHODS},
            "r3_ece": {m: [float(ece_r3[m][:, :, ni].mean()) for ni in range(len(NOISE_LEVELS))] for m in METHODS},
            "r5_macro_ap": {m: [float(ap_r5[m][:, :, ni].mean()) for ni in range(len(NOISE_LEVELS))] for m in METHODS},
            "r3_ci_eta20": {m: cluster_bootstrap_mean(ap_r3[m][:, :, 4]) for m in METHODS},
            "r3_tests_eta20": {
                "vs_dense_bm25": paired_cluster_test_greater(ap_r3["proposed_sys1_cov_cmi"][:, :, 4], ap_r3["dense_bm25_l2logreg"][:, :, 4]),
                "vs_naive_rocchio": paired_cluster_test_greater(ap_r3["proposed_sys1_cov_cmi"][:, :, 4], ap_r3["sys1_naive_rocchio_marg_mi"][:, :, 4]),
                "vs_ranksteer": paired_cluster_test_greater(ap_r3["proposed_sys1_cov_cmi"][:, :, 4], ap_r3["ranksteer_llm"][:, :, 4]),
            },
        }
        results_by_mode[mode] = mode_summary

    out_payload = {
        "experiment": "exp2_click_noise_robustness",
        "num_topics": n_topics,
        "trajectories_per_topic": n_traj,
        "modes": results_by_mode,
        "elapsed_sec": time.perf_counter() - t0_all,
    }
    out_file = OUT_DIR / "exp2_click_noise_robustness.json"
    out_file.write_text(json.dumps(out_payload, indent=2))
    print(f"[Exp 2] Completed in {out_payload['elapsed_sec']:.2f}s -> {out_file}")
    for mode in MODES:
        print(f"=== Mode: {mode} (R3 = 15 clicks) ===")
        for m in METHODS:
            vals = " | ".join(f"{v:.4f}" for v in results_by_mode[mode]["r3_macro_ap"][m])
            eces = " | ".join(f"{v:.4f}" for v in results_by_mode[mode]["r3_ece"][m])
            print(f"  {m:28s} AP : {vals}")
            print(f"  {m:28s} ECE: {eces}")


if __name__ == "__main__":
    main()
