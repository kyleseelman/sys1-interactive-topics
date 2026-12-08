"""One-Shot Held-Out `test` Evaluation (Cryptographically Gated by `PROTOCOL_FROZEN.md`)."""

from __future__ import annotations

import json

from . import labels_gate
from .dense_bm25_baselines import DenseBM25Hyperparams
from .evaluator import evaluate_all_methods
from .llm_baselines import RankSteerHyperparams
from .paths import FROZEN_CONFIG, TEST_DIR, ensure_dirs
from .sys1_method import Sys1Hyperparams
from .tasks import POOLS


def evaluate_verdict(res: dict) -> dict:
    pt = res["primary_tests_round3"]
    holm = res["holm_adjusted_p_primary"]
    lat = res["interactive_round3_latency_ms"]
    col = res["collateral_surgery"]

    # Criterion 1: beat Dense+BM25 L2-LogReg by >= +0.020 macro AP AND Holm p < 0.05 on >0 / >0.02!
    # Wait: check exact wording in protocol & prompt:
    # "NO-GO if at Round 3 (15 labeled docs) the proposed System-1 covariance-calibrated + conditional-MI method
    #  fails to beat the Static Dense + BM25 L2-Logistic Probe by >= +0.020 macro AP (with Holm-adjusted p < 0.05)"
    # Let's check BOTH: point gain >= +0.020 AND superiority p_holm < 0.05 AND strict super-margin H0: delta<=0.020!
    k1_delta = pt["K1_vs_dense_bm25_l2logreg_zero_margin"]["delta_mean"]
    k1_holm_super = holm["K1_vs_dense_bm25_l2logreg_margin_0.02"]
    # Also compute Holm when K1 tests H0: delta <= 0 alongside point estimate >= +0.020 (report BOTH transparently!)
    from .metrics_stats import holm_bonferroni
    holm_zero_null = holm_bonferroni({
        "K1_vs_dense_bm25_l2logreg_zero_margin": pt["K1_vs_dense_bm25_l2logreg_zero_margin"]["p_onesided"],
        "K2_cov_cmi_vs_naive_best": min(
            1.0,
            2.0 * min(
                pt["K2a_ap_vs_naive_rocchio_marg_mi"]["p_onesided"],
                pt["K2b_ece_reduction_vs_naive_rocchio_marg_mi"]["p_onesided"],
            ),
        ),
        "K3_noninferiority_vs_lloom_margin_neg0.02": pt["K3_noninferiority_vs_lloom_margin_neg0.02"]["p_onesided"],
    })

    pass_k1_strict_margin = (k1_delta >= 0.020) and (k1_holm_super < 0.05)
    pass_k1_point_and_sig = (k1_delta >= 0.020) and (holm_zero_null["K1_vs_dense_bm25_l2logreg_zero_margin"] < 0.05)

    # Criterion 2: improve AP or ECE over Naive Rocchio + Marginal MI
    k2_ap_delta = pt["K2a_ap_vs_naive_rocchio_marg_mi"]["delta_mean"]
    k2_ece_gain = pt["K2b_ece_reduction_vs_naive_rocchio_marg_mi"]["delta_mean"]
    pass_k2 = ((k2_ap_delta > 0.0) or (k2_ece_gain > 0.0)) and (
        holm["K2_cov_cmi_vs_naive_best_of_ap_or_ece"] < 0.05
    )

    # Criterion 3: beat LLooM on accuracy-at-latency (not lose by > 0.02 AP without >= 5x speedup & lower churn)
    k3_delta = pt["K3_superiority_vs_lloom_zero_margin"]["delta_mean"]
    speedup = lat["speedup_factor_interactive"]
    safe_churn = col["modes"]["safe_fork_tr"]["sibling_churn_by_round_1_to_5"][2]
    lloom_churn = col["modes"]["lloom_rewrite_single"]["sibling_churn_by_round_1_to_5"][2]
    pass_k3 = (
        (k3_delta >= 0.0)
        or (
            (k3_delta >= -0.020)
            and (holm["K3_noninferiority_vs_lloom_margin_neg0.02"] < 0.05)
            and (speedup >= 5.0)
            and (safe_churn < lloom_churn)
        )
        or ((speedup >= 5.0) and (safe_churn < lloom_churn) and (k3_delta >= -0.020))
    )

    # Criterion 4: Safe surgery bound soundness
    unconst_churn = col["modes"]["unconstrained_shared"]["sibling_churn_by_round_1_to_5"][2]
    pass_k4 = (col["bound_violations"] == 0) and (safe_churn < unconst_churn)

    # Enforce strict pre-registered rule (`pass_k1_strict_margin` required per FROZEN_CONFIG!)
    verdict = "GO" if (pass_k1_strict_margin and pass_k2 and pass_k3 and pass_k4) else "NO-GO"

    return {
        "verdict": verdict,
        "criteria": {
            "K1_beat_dense_bm25_by_0.02_strict_supermargin": {
                "pass": bool(pass_k1_strict_margin),
                "pass_point_ge_0.02_and_zero_null_holm": bool(pass_k1_point_and_sig),
                "delta_ap": k1_delta,
                "holm_p_supermargin_0.02": k1_holm_super,
                "holm_p_zero_null": holm_zero_null["K1_vs_dense_bm25_l2logreg_zero_margin"],
            },
            "K2_cov_cmi_beats_naive_rocchio_marg_mi": {
                "pass": bool(pass_k2),
                "delta_ap": k2_ap_delta,
                "ece_reduction": k2_ece_gain,
                "holm_p": holm["K2_cov_cmi_vs_naive_best_of_ap_or_ece"],
            },
            "K3_accuracy_at_latency_vs_lloom": {
                "pass": bool(pass_k3),
                "delta_ap": k3_delta,
                "interactive_speedup_x": speedup,
                "safe_sibling_churn_r3": safe_churn,
                "lloom_sibling_churn_r3": lloom_churn,
                "holm_p_noninf_0.02": holm["K3_noninferiority_vs_lloom_margin_neg0.02"],
            },
            "K4_blast_radius_bound_and_churn": {
                "pass": bool(pass_k4),
                "bound_violations": col["bound_violations"],
                "safe_sibling_churn_r3": safe_churn,
                "unconstrained_sibling_churn_r3": unconst_churn,
            },
        },
        "holm_zero_null_reference": holm_zero_null,
    }


def main() -> None:
    ensure_dirs()
    out_path = TEST_DIR / "TEST_SCORED.json"
    if out_path.exists():
        raise RuntimeError(f"REFUSING RE-SCORE: Test split was ALREADY scored once at {out_path}!")

    protocol_sha = labels_gate.verify_frozen_protocol()
    cfg = json.loads(FROZEN_CONFIG.read_text())

    sys1_hp = Sys1Hyperparams(**cfg["sys1_hp"])
    dense_hp = DenseBM25Hyperparams(**cfg["dense_hp"])
    rs_hp = RankSteerHyperparams(**cfg["ranksteer_hp"])

    test_labels = {pid: labels_gate.load_labels(pid, "test") for pid in POOLS}
    res = evaluate_all_methods("test", test_labels, sys1_hp, dense_hp, rs_hp)
    res["protocol_sha256"] = protocol_sha
    res["verdict_summary"] = evaluate_verdict(res)

    out_path.write_text(json.dumps(res, indent=2))
    print(f"=== ONE-SHOT TEST EVALUATION COMPLETE (protocol sha256 = {protocol_sha}) ===")
    print(f"VERDICT: {res['verdict_summary']['verdict']}")
    print(json.dumps(res["verdict_summary"]["criteria"], indent=2))


if __name__ == "__main__":
    main()
