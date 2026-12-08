"""Unit tests for covariance-calibrated invariance to duplicated predicates and Conditional MI vs Marginal MI."""

from __future__ import annotations

import numpy as np

from sys1_interactive_refinement.metrics_stats import compute_ece
from sys1_interactive_refinement.sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    fit_cov_laplace_active,
    fit_naive_rocchio_marg_mi_round,
    marginal_mi_score,
    predict_sys1_model,
    select_births_cmi,
)


def test_covariance_calibration_eliminates_double_counting_and_cmi_beats_marginal_mi():
    rng = np.random.default_rng(42)
    N_fit = 500
    # Latent orthogonal factors: z_broad (shared domain), z_excl (true sibling exclusion)
    z_broad = rng.normal(0.0, 1.8, size=N_fit)
    z_excl = rng.normal(0.0, 1.8, size=N_fit)

    # Gold topic requires z_broad > 0.8 AND z_excl < 0.0
    true_logit = -2.2 + 1.4 * z_broad - 1.6 * z_excl
    probs_true = 1.0 / (1.0 + np.exp(-true_logit))
    y_all = (rng.uniform(size=N_fit) < probs_true).astype(int)

    # Construct predicate bank:
    # q0 = seed (~ z_broad)
    # q1..q4 = 4 near-identical redundant paraphrases of q0!
    # q5 = orthogonal exclusion predicate (~ z_excl)!
    # q6, q7 = noise
    X = np.column_stack([
        z_broad + rng.normal(0, 0.02, N_fit),
        z_broad + rng.normal(0, 0.02, N_fit),
        z_broad + rng.normal(0, 0.02, N_fit),
        z_broad + rng.normal(0, 0.02, N_fit),
        z_broad + rng.normal(0, 0.02, N_fit),
        z_excl + rng.normal(0, 0.05, N_fit),
        rng.normal(0, 1.0, N_fit),
        rng.normal(0, 1.0, N_fit),
    ])

    hp = Sys1Hyperparams(cov_shrinkage=0.02, cov_ridge=0.01, reg_lambda=1.5, max_births_per_round=1)
    cov = FitCovarianceModel(X, shrinkage=hp.cov_shrinkage, ridge=hp.cov_ridge)

    # Draw 20 feedback examples enriched with z_broad > 0
    cand_docs = np.where(z_broad > 0.2)[0][:20]
    clicks = [
        {"doc_idx": int(i), "y": int(y_all[i]), "stratum": "top", "stratum_size": int(np.sum(z_broad > 0.2))}
        for i in cand_docs[:16]
    ] + [
        {"doc_idx": int(i), "y": int(y_all[i]), "stratum": "bg", "stratum_size": int(np.sum(z_broad <= 0.2))}
        for i in np.where(z_broad <= 0.2)[0][:4]
    ]

    # 1. Check near-invariance of CovLaplace when adding 4 redundant copies [0,1,2,3,4] vs [0] alone!
    m_single = fit_cov_laplace_active(X, cov, [0], [0], clicks, T_topics=10, hp=hp)
    m_dup5 = fit_cov_laplace_active(X, cov, [0, 1, 2, 3, 4], [0], clicks, T_topics=10, hp=hp)
    p_single, lin_single = predict_sys1_model(m_single, X, cov)
    p_dup5, lin_dup5 = predict_sys1_model(m_dup5, X, cov)

    corr = np.corrcoef(lin_single, lin_dup5)[0, 1]
    slope_ratio_cov = float(np.std(lin_dup5) / np.std(lin_single))
    assert corr > 0.999
    # Slope is invariant to 4 redundant copies (within 2%)!
    assert abs(slope_ratio_cov - 1.0) < 0.02, f"Unexpected slope ratio {slope_ratio_cov}"

    # Contrast with Naive Rocchio on 5 copies vs 1 copy: slope inflates by > 1.5x due to double-counting!
    r_single = fit_naive_rocchio_marg_mi_round(X, cov, [0], [], [0], clicks, T_topics=10, hp=hp)
    r_dup5 = fit_naive_rocchio_marg_mi_round(X, cov, [0, 1, 2, 3, 4], [], [0], clicks, T_topics=10, hp=hp)
    _, rlin1 = predict_sys1_model(r_single, X, cov, use_mackay=False)
    _, rlin5 = predict_sys1_model(r_dup5, X, cov, use_mackay=False)
    slope_ratio_naive = float(np.std(rlin5) / np.std(rlin1))
    assert slope_ratio_naive > 1.5 * slope_ratio_cov

    # 2. Verify CMI selects the orthogonal exclusion predicate q5 (idx 5) over redundant paraphrases 1..4!
    birthed = select_births_cmi(
        X, cov, active_idx=[0], cand_pool=[1, 2, 3, 4, 5, 6, 7],
        initial_idx=[0], clicks=clicks, T_topics=10, hp=hp, cur_model=m_single,
    )
    assert birthed == [5], f"Expected CMI to birth orthogonal exclusion predicate 5, got {birthed}"

    # And ECE of CovLaplace + CMI is much lower than Naive Rocchio on 5 redundant copies
    m_with_excl = fit_cov_laplace_active(X, cov, [0, 5], [0], clicks, T_topics=10, hp=hp)
    p_cov_excl, _ = predict_sys1_model(m_with_excl, X, cov)
    p_naive5, _ = predict_sys1_model(r_dup5, X, cov, use_mackay=False)
    assert compute_ece(y_all, p_cov_excl) < compute_ece(y_all, p_naive5)
