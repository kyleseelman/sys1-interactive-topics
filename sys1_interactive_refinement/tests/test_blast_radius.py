"""Unit tests proving validity of the analytical Cauchy-Schwarz/margin blast-radius upper bound."""

from __future__ import annotations

import numpy as np

from sys1_interactive_refinement.sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    analytical_blast_radius_bound,
    run_single_topic_surgery_comparison,
)


def test_analytical_blast_radius_bound_never_violated_across_50_trials():
    rng = np.random.default_rng(20261117)
    N_fit, N_eval, M, T = 300, 400, 24, 8

    X_fit = rng.normal(0.0, 2.0, size=(N_fit, M))
    # Inject strong correlations across predicates
    shared_f = rng.normal(0.0, 1.5, size=(N_fit, 3))
    X_fit[:, :9] += np.repeat(shared_f, 3, axis=1)

    X_eval = rng.normal(0.0, 2.0, size=(N_eval, M))
    shared_e = rng.normal(0.0, 1.5, size=(N_eval, 3))
    X_eval[:, :9] += np.repeat(shared_e, 3, axis=1)

    cov = FitCovarianceModel(X_fit, shrinkage=0.15, ridge=0.05)

    for trial in range(50):
        old_scores = rng.normal(-1.8, 1.4, size=(N_eval, T))
        t_idx = int(trial % T)
        delta_b = float(rng.normal(0.0, 0.8))
        delta_w = rng.normal(0.0, 0.35, size=M)

        res = analytical_blast_radius_bound(
            old_scores,
            target_t_zero_based=t_idx,
            delta_b=delta_b,
            delta_w_full=delta_w,
            cov_model=cov,
            X_eval=X_eval,
            other_threshold_prob=0.22,
        )
        assert res["inter_sibling_churn"] == 0.0, "Forked update MUST have identically zero inter-sibling churn!"
        assert res["bound_valid"], (
            f"Trial {trial}: analytical bound {res['analytical_bound']:.4f} < "
            f"empirical churn {res['empirical_sibling_churn']:.4f}"
        )


def test_safe_fork_tr_caps_churn_vs_unconstrained_shared():
    rng = np.random.default_rng(99)
    N_fit, N_eval, M, T = 260, 260, 16, 6
    X_fit = rng.normal(0.0, 2.2, size=(N_fit, M))
    X_eval = rng.normal(0.0, 2.2, size=(N_eval, M))
    cov = FitCovarianceModel(X_fit)
    hp = Sys1Hyperparams(churn_budget=0.03)

    # Build 6 topics sharing slots [4, 5, 6] as macro & score rubrics
    r0_models = []
    for t in range(T):
        r0_models.append({
            "active_idx": [t, 6, 7, 8],
            "w": np.array([0.85, 0.35, 0.25, 0.25], dtype=np.float64),
            "b": -1.4,
            "H_inv": np.zeros((4, 4)),
        })

    # Aggressive update on topic 0 that births item 12 and shifts weights strongly
    cand_m0 = {
        "active_idx": [0, 6, 7, 8, 12],
        "w": np.array([1.8, -0.9, 0.7, -0.6, 1.9], dtype=np.float64),
        "b": 0.4,
        "H_inv": np.zeros((5, 5)),
    }

    comp_fit = run_single_topic_surgery_comparison(r0_models, cand_m0, 0, X_fit, X_fit, cov, hp)
    comp_eval = run_single_topic_surgery_comparison(r0_models, cand_m0, 0, X_fit, X_eval, cov, hp)

    assert comp_fit["safe_fork_tr"]["empirical_sibling_churn"] <= hp.churn_budget + 1e-9
    assert comp_eval["safe_fork_tr"]["inter_sibling_churn"] == 0.0
    assert comp_eval["safe_fork_tr"]["bound_valid"]
    assert comp_eval["unconstrained_shared"]["inter_sibling_churn"] > 0.0
    assert comp_eval["safe_fork_tr"]["empirical_sibling_churn"] <= comp_eval["fork_only"]["empirical_sibling_churn"]
