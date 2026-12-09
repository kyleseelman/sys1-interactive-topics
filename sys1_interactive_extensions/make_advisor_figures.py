"""Generate publication-grade figures for the Calibrated Question-Space paper.

Reads frozen artifacts (without modifying `sys1-interactive-refinement-20261117/`)
and writes all five publication figures to `EXT_DIR / "plots"` and `EXT_DIR / "paper_acl" / "figures"`:
  1. `fig1_core_pareto_and_domains.png`
  2. `learning_curves_test.png`
  3. `calibration_and_collateral_test.png`
  4. `fig2_imperfect_seeds_and_noise_robustness.png`
  5. `fig3_backbone_portability_and_bills_scaleup.png`
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE = Path("/home/builder/workspace")
FROZEN_RES = WORKSPACE / "entry_points" / "results" / "sys1-interactive-refinement-20261117" / "test" / "TEST_SCORED.json"
EXT_DIR = WORKSPACE / "entry_points" / "results" / "sys1-interactive-extensions-20261119"
PLOTS_DIR = EXT_DIR / "plots"
PAPER_FIGS_DIR = EXT_DIR / "paper_acl" / "figures"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    })


def make_fig1() -> Path:
    d_test = json.loads(FROZEN_RES.read_text())
    d_e5 = json.loads((EXT_DIR / "exp5_bert_vs_jev.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), gridspec_kw={"width_ratios": [1.08, 1.12]})

    # --- Panel A: Per-Domain Held-Out Macro-AP & Coupled Partition F1 at Round 3 (15 Clicks) ---
    bp = d_test["by_corpus_round3"]
    domains = [
        "Congressional Bills\n(20 CAP Subtopics)",
        "20 Newsgroups\n(10 Sibling Topics)",
        "OHSUMED Clinical\n(6 MeSH Near-Misses)",
        "All 36 Topics\n(Coupled F1)",
    ]
    x = np.arange(len(domains))
    w = 0.16

    v_prop = [
        bp["bills_20"]["proposed_sys1_cov_cmi"]["macro_ap"],
        bp["ng20_10"]["proposed_sys1_cov_cmi"]["macro_ap"],
        bp["ohsumed_6"]["proposed_sys1_cov_cmi"]["macro_ap"],
        d_test["learning_curves"]["proposed_sys1_cov_cmi"]["partition_f1_mean_by_round"][3],
    ]
    v_rank = [
        bp["bills_20"]["ranksteer_llm"]["macro_ap"],
        bp["ng20_10"]["ranksteer_llm"]["macro_ap"],
        bp["ohsumed_6"]["ranksteer_llm"]["macro_ap"],
        d_test["learning_curves"]["ranksteer_llm"]["partition_f1_mean_by_round"][3],
    ]
    v_lloom = [
        bp["bills_20"]["lloom_rewrite"]["macro_ap"],
        bp["ng20_10"]["lloom_rewrite"]["macro_ap"],
        bp["ohsumed_6"]["lloom_rewrite"]["macro_ap"],
        d_test["learning_curves"]["lloom_rewrite"]["partition_f1_mean_by_round"][3],
    ]
    v_naive = [
        bp["bills_20"]["sys1_naive_rocchio_marg_mi"]["macro_ap"],
        bp["ng20_10"]["sys1_naive_rocchio_marg_mi"]["macro_ap"],
        bp["ohsumed_6"]["sys1_naive_rocchio_marg_mi"]["macro_ap"],
        d_test["learning_curves"]["sys1_naive_rocchio_marg_mi"]["partition_f1_mean_by_round"][3],
    ]
    v_dense = [
        bp["bills_20"]["dense_bm25_l2logreg"]["macro_ap"],
        bp["ng20_10"]["dense_bm25_l2logreg"]["macro_ap"],
        bp["ohsumed_6"]["dense_bm25_l2logreg"]["macro_ap"],
        d_test["learning_curves"]["dense_bm25_l2logreg"]["partition_f1_mean_by_round"][3],
    ]

    b1 = ax1.bar(x - 2 * w, v_prop, width=w, color="#1f6feb", edgecolor="#111111", lw=0.7, label="Q-Space SafeFork (Jeff-12B)")
    ax1.bar(x - w, v_rank, width=w, color="#8b5a2b", edgecolor="#111111", lw=0.7, label="RankSteer (Qwen2.5-7B)")
    ax1.bar(x, v_naive, width=w, color="#d97706", edgecolor="#111111", lw=0.7, label="Q-Space Naive Rocchio")
    ax1.bar(x + w, v_lloom, width=w, color="#0d9488", edgecolor="#111111", lw=0.7, label="LLooM Criteria-Rewrite")
    b5 = ax1.bar(x + 2 * w, v_dense, width=w, color="#dc2626", edgecolor="#111111", lw=0.7, label="BGE-large + BM25 L2-LR")

    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f6feb")
    for b in b5:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4, color="#991b1b")

    ax1.set_xticks(x)
    ax1.set_xticklabels(domains, fontsize=8.6)
    ax1.set_ylim(0.42, 1.09)
    ax1.set_ylabel("Held-Out Test Macro-AP (Cols 1–3) / Coupled F1 (Col 4)")
    ax1.set_title("A. Domain Breakdown & Coupled Partition F1 (15 Clicks)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, ncol=2)

    # --- Panel B: Accuracy vs Interactive Latency & Calibration Pareto (Round 3 = 15 Clicks) ---
    lc = d_test["learning_curves"]
    mb = d_e5["all_36_topics_r3"]["modernbert_large_calibrated"]
    pts = [
        ("Q-Space SafeFork (Jeff-12B)", lc["proposed_sys1_cov_cmi"]["macro_ap_by_round"][3], lc["proposed_sys1_cov_cmi"]["mean_update_ms_by_round"][3], lc["proposed_sys1_cov_cmi"]["ece_by_round"][3], "#1f6feb", "o", (10, 2)),
        ("Q-Space Weight-Only (No Birth)", lc["sys1_weight_only_nobirth"]["macro_ap_by_round"][3], max(2.5, lc["sys1_weight_only_nobirth"]["mean_update_ms_by_round"][3]), lc["sys1_weight_only_nobirth"]["ece_by_round"][3], "#6e40c9", "s", (8, -15)),
        ("RankSteer (Qwen2.5-7B Act-Steer)", lc["ranksteer_llm"]["macro_ap_by_round"][3], max(1.2, lc["ranksteer_llm"]["mean_update_ms_by_round"][3]), lc["ranksteer_llm"]["ece_by_round"][3], "#8b5a2b", "D", (8, -3)),
        ("Q-Space Naive Rocchio (ECE=0.246)", lc["sys1_naive_rocchio_marg_mi"]["macro_ap_by_round"][3], max(2.0, lc["sys1_naive_rocchio_marg_mi"]["mean_update_ms_by_round"][3]), lc["sys1_naive_rocchio_marg_mi"]["ece_by_round"][3], "#d97706", "^", (8, 4)),
        ("Q-Space SafeFork (ModernBERT 0.4B)", mb["round_ap"]["3"]["mean"], mb["median_cpu_round_ms"], mb["round_ece"]["3"]["mean"], "#2563eb", "p", (8, -12)),
        ("LLooM Criteria-Rewrite\n(32.1 s / round, 1,783x slower)", lc["lloom_rewrite"]["macro_ap_by_round"][3], lc["lloom_rewrite"]["mean_update_ms_by_round"][3], lc["lloom_rewrite"]["ece_by_round"][3], "#0d9488", "P", (-142, 16)),
        ("BGE-large + BM25 L2-LogReg", lc["dense_bm25_l2logreg"]["macro_ap_by_round"][3], lc["dense_bm25_l2logreg"]["mean_update_ms_by_round"][3], lc["dense_bm25_l2logreg"]["ece_by_round"][3], "#dc2626", "X", (8, 5)),
        ("BGE-large + BM25 Rocchio", lc["dense_bm25_rocchio"]["macro_ap_by_round"][3], max(5.0, lc["dense_bm25_rocchio"]["mean_update_ms_by_round"][3]), lc["dense_bm25_rocchio"]["ece_by_round"][3], "#ef4444", "v", (8, -12)),
    ]

    ax2.axvspan(0.5, 100.0, color="#e8f4fd", alpha=0.45, label="Sub-100 ms Interactive Zone")
    for name, ap, ms, ece, col, mk, offset in pts:
        is_lead = "Jeff-12B" in name
        sz = 155 if is_lead else (115 if "ModernBERT" in name else 95)
        ax2.scatter([ms], [ap], s=sz, c=col, marker=mk, edgecolors="#111111", linewidths=0.9, zorder=4)
        ax2.annotate(
            f"{name}\n(AP={ap:.3f}, ECE={ece:.3f}, {ms:.1f}ms)" if is_lead else f"{name} ({ap:.3f})",
            xy=(ms, ap),
            xytext=offset,
            textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color="#0d9488", lw=0.8) if "LLooM" in name else None,
            fontsize=8.0,
            fontweight="bold" if (is_lead or "ModernBERT" in name) else "normal",
            color="#111111",
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.7, 90000)
    ax2.set_ylim(0.575, 0.805)
    ax2.set_xlabel("Interactive Single-Topic Round Latency on Held-Out Corpus (ms, log scale)")
    ax2.set_ylabel("Held-Out Test Macro-AP at Round 3 (15 Clicks, 36 Topics)")
    ax2.set_title("B. Accuracy vs. Interactive Round Latency (15 Clicks)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout(pad=1.3)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "fig1_core_pareto_and_domains.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_clean_core_curves() -> tuple[Path, Path]:
    d_test = json.loads(FROZEN_RES.read_text())
    d_e5 = json.loads((EXT_DIR / "exp5_bert_vs_jev.json").read_text())
    clicks_x = [0, 5, 10, 15, 20, 25]
    lc = d_test["learning_curves"]

    labels = {
        "proposed_sys1_cov_cmi": "Q-Space SafeFork (Jeff-12B)",
        "sys1_weight_only_nobirth": "Q-Space Weight-Only (No Birth)",
        "ranksteer_llm": "RankSteer (Qwen2.5-7B Act-Steer)",
        "sys1_naive_rocchio_marg_mi": "Q-Space Naive Rocchio + MargMI",
        "lloom_rewrite": "LLooM Prompt-Rewrite Loop",
        "dense_bm25_l2logreg": "BGE-large + BM25 L2-LogReg",
        "dense_bm25_rocchio": "BGE-large + BM25 Rocchio",
    }
    colors = {
        "proposed_sys1_cov_cmi": "#1f6feb",
        "sys1_weight_only_nobirth": "#2ca02c",
        "ranksteer_llm": "#8c564b",
        "sys1_naive_rocchio_marg_mi": "#9467bd",
        "lloom_rewrite": "#0d9488",
        "dense_bm25_l2logreg": "#dc2626",
        "dense_bm25_rocchio": "#ff7f0e",
    }

    # 1) Learning curves (Macro-AP + Coupled Partition F1)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for m in labels:
        lw = 2.6 if m == "proposed_sys1_cov_cmi" else 1.8
        ls = "-" if m in ("proposed_sys1_cov_cmi", "dense_bm25_l2logreg", "lloom_rewrite") else "--"
        axes[0].plot(clicks_x, lc[m]["macro_ap_by_round"], marker="o", linewidth=lw, linestyle=ls, color=colors[m], label=labels[m])
        axes[1].plot(clicks_x, lc[m]["partition_f1_mean_by_round"], marker="s", linewidth=lw, linestyle=ls, color=colors[m], label=labels[m])

    # Overlay ModernBERT (Rounds 0..3 = 0..15 clicks) on Macro-AP panel
    mb_ap = [d_e5["all_36_topics_r3"]["modernbert_large_calibrated"]["round_ap"][str(r)]["mean"] for r in range(4)]
    axes[0].plot([0, 5, 10, 15], mb_ap, marker="p", linewidth=2.2, linestyle="-.", color="#2563eb", label="Q-Space SafeFork (ModernBERT 0.4B)")

    for ax, ttl, ylab in [
        (axes[0], "A. Held-Out Test Macro-AP vs. Feedback Clicks", "Macro Average Precision (36 Topics)"),
        (axes[1], "B. Coupled Partition Macro-F1 vs. Feedback Clicks", "Coupled Partition Macro-F1"),
    ]:
        ax.axvline(15, color="#555555", linestyle=":", linewidth=1.2, label="Primary Endpoint (15 clicks)")
        ax.set_xlabel("Cumulative User-Judged Documents (5 clicks / round)")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.grid(True, linestyle=":", alpha=0.4)
    axes[0].legend(fontsize=7.6, loc="lower right", frameon=True)
    fig.tight_layout()
    p_lc = PLOTS_DIR / "learning_curves_test.png"
    fig.savefig(p_lc, bbox_inches="tight")
    plt.close(fig)

    # 2) ECE Calibration & Collateral Sibling Churn
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    for m in ("proposed_sys1_cov_cmi", "sys1_naive_rocchio_marg_mi", "dense_bm25_l2logreg", "lloom_rewrite", "ranksteer_llm"):
        lw = 2.6 if m == "proposed_sys1_cov_cmi" else 1.8
        axes[0].plot(clicks_x, lc[m]["ece_by_round"], marker="o", linewidth=lw, color=colors[m], label=labels[m])
    mb_ece = [d_e5["all_36_topics_r3"]["modernbert_large_calibrated"]["round_ece"][str(r)]["mean"] for r in range(4)]
    axes[0].plot([0, 5, 10, 15], mb_ece, marker="p", linewidth=2.1, linestyle="-.", color="#2563eb", label="Q-Space SafeFork (ModernBERT 0.4B)")
    axes[0].axvline(15, color="#555555", linestyle=":", linewidth=1.2)
    axes[0].set_xlabel("Cumulative User-Judged Documents")
    axes[0].set_ylabel("Expected Calibration Error (15-bin ECE, lower is better)")
    axes[0].set_title("A. Probability Calibration (ECE) Across Rounds")
    axes[0].grid(True, linestyle=":", alpha=0.4)
    axes[0].legend(fontsize=7.6, frameon=True)

    col_modes = d_test["collateral_surgery"]["modes"]
    r_x = [5, 10, 15, 20, 25]
    axes[1].plot(r_x, col_modes["unconstrained_shared"]["sibling_churn_by_round_1_to_5"], marker="^", linewidth=2.2, color="#dc2626", label="Unconstrained Shared-Question Edit (Empirical)")
    axes[1].plot(r_x, col_modes["fork_only"]["sibling_churn_by_round_1_to_5"], marker="s", linewidth=2.0, color="#ff7f0e", label="Fork-Only (alpha=1, Empirical)")
    axes[1].plot(r_x, col_modes["lloom_rewrite_single"]["sibling_churn_by_round_1_to_5"], marker="d", linewidth=1.8, linestyle="--", color="#0d9488", label="LLooM Prompt-Rewrite (Empirical)")
    axes[1].plot(r_x, col_modes["safe_fork_tr"]["sibling_churn_by_round_1_to_5"], marker="o", linewidth=2.6, color="#1f6feb", label="Proposed SafeFork + Trust-Region (Empirical)")
    axes[1].plot(r_x, col_modes["safe_fork_tr"]["analytical_bound_by_round_1_to_5"], marker="o", linewidth=1.8, linestyle=":", color="#0b3c68", label="Analytical Blast-Radius Upper Bound")
    axes[1].set_xlabel("Single-Topic Refinement Clicks (Rounds 1..5)")
    axes[1].set_ylabel("Sibling Assignment Flip Rate Pr[t_hat flips | t' != t*]")
    axes[1].set_title("B. Collateral Sibling Drift & Analytical Bound")
    axes[1].grid(True, linestyle=":", alpha=0.4)
    axes[1].legend(fontsize=7.6, frameon=True)
    fig.tight_layout()
    p_cal = PLOTS_DIR / "calibration_and_collateral_test.png"
    fig.savefig(p_cal, bbox_inches="tight")
    plt.close(fig)
    return p_lc, p_cal


def make_fig2() -> Path:
    d_1b = json.loads((EXT_DIR / "exp1b_and_fair_ops.json").read_text())
    d_2 = json.loads((EXT_DIR / "exp2_click_noise_robustness.json").read_text())
    d_3 = json.loads((EXT_DIR / "exp3_codebook_operations.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))

    clicks_x = [0, 5, 10, 15, 20, 25, 30]
    c1b = d_1b["exp1b_exploratory_macro_curves"]
    series_a = [
        ("Q-Space Cov-Laplace + CMI (Full Bank)", c1b["exploratory_cmi_full_bank"]["ap_by_round"], "#1f6feb", "-", "o", 2.4),
        ("Q-Space CMI (No Subtopic Title Qs)", c1b["exploratory_cmi_strict_no_seed_noul"]["ap_by_round"], "#0969da", "--", "s", 2.0),
        ("Strong-Prior CMI (w0=0.80)", c1b["frozen_strongprior_cmi_full_bank"]["ap_by_round"], "#3b82f6", ":", "^", 1.7),
        ("Q-Space Weight-Only (No Question Birth)", c1b["sys1_weight_only_macro"]["ap_by_round"], "#7c3aed", "-.", "D", 1.9),
        ("BGE-large + BM25 L2-LogReg (Macro Seed)", c1b["dense_bm25_l2logreg_macro"]["ap_by_round"], "#dc2626", "-", "X", 2.0),
    ]
    for lbl, vals, col, ls, mk, lw in series_a:
        ax1.plot(clicks_x, vals, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.2)

    ax1.annotate(
        "+0.272 AP from\nActive CMI Birth!",
        xy=(25, c1b["exploratory_cmi_full_bank"]["ap_by_round"][5]),
        xytext=(13.5, 0.50),
        arrowprops=dict(arrowstyle="->", color="#1f6feb", lw=1.2),
        fontsize=8.3,
        fontweight="bold",
        color="#1f6feb",
    )
    ax1.set_xlabel("User Feedback Clicks from Coarse Macro Seed")
    ax1.set_ylabel("Held-Out Test Macro-AP (36 Topics)")
    ax1.set_title("A. Over-Broad Macro Seeds (R0 ≈ 0.33)")
    ax1.set_ylim(0.25, 0.74)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True)

    noise_pct = [int(round(100 * x)) for x in d_2["modes"]["sibling_boundary_confusion"]["noise_levels"]]
    m_sbc = d_2["modes"]["sibling_boundary_confusion"]["r3_macro_ap"]
    m_sym = d_2["modes"]["symmetric_flip"]["r3_macro_ap"]

    ax2.plot(noise_pct, m_sbc["proposed_sys1_cov_cmi"], color="#1f6feb", marker="o", lw=2.4, label="Q-Space SafeFork (Sibling-Conf.)")
    ax2.plot(noise_pct, m_sym["proposed_sys1_cov_cmi"], color="#1f6feb", linestyle="--", marker="o", lw=1.7, alpha=0.8, label="Q-Space SafeFork (Symmetric Flip)")
    ax2.plot(noise_pct, m_sbc["ranksteer_llm"], color="#8b5a2b", marker="D", lw=1.8, label="RankSteer (Qwen2.5-7B)")
    ax2.plot(noise_pct, m_sbc["sys1_naive_rocchio_marg_mi"], color="#d97706", marker="^", lw=1.9, label="Q-Space Naive + MargMI (ECE=0.25)")
    ax2.plot(noise_pct, m_sbc["dense_bm25_l2logreg"], color="#dc2626", marker="X", lw=2.0, label="BGE+BM25 L2-LR (Sibling-Conf.)")
    ax2.plot(noise_pct, m_sym["dense_bm25_l2logreg"], color="#dc2626", linestyle="--", marker="X", lw=1.6, alpha=0.8, label="BGE+BM25 L2-LR (Symmetric)")

    ax2.set_xlabel("Click Noise Base Rate η (% — 2η FP on Siblings)")
    ax2.set_ylabel("Held-Out Test Macro-AP at 15 Clicks")
    ax2.set_title("B. Annotator Click Noise Robustness")
    ax2.set_ylim(0.45, 0.80)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True)

    sp = d_1b["fair_op1_split_15clicks"]
    mg = d_3["op2_merge"]
    ex = d_1b["fair_op3_exclude_nearmiss"]

    cats = ["SPLIT\n(Pair AP)", "MERGE\n(Merged AP)", "EXCLUDE\n(Target AP)"]
    prop_vals = [
        sp["proposed_exploratory_cmi_safefork"]["pair_ap"],
        mg["proposed_disjunction_safefork"]["merged_ap"],
        ex["proposed_safefork_tr"]["target_ap"],
    ]
    dense_vals = [
        sp["dense_bm25_macro_l2logreg"]["pair_ap"],
        mg["dense_bm25_merged"]["merged_ap"],
        ex["dense_bm25_l2logreg"]["target_ap"],
    ]
    alt_vals = [
        sp["sys1_weight_only"]["pair_ap"],
        mg["naive_score_avg"]["merged_ap"],
        ex["edtm_sinkhorn_ot"]["target_ap"],
    ]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax3.bar(x - w, prop_vals, width=w, color="#1f6feb", edgecolor="#111111", lw=0.7, label="Proposed Q-Space SafeFork")
    b2 = ax3.bar(x, alt_vals, width=w, color="#d97706", edgecolor="#111111", lw=0.7, label="Ablation (No-Birth / Avg / EdTM-OT)")
    b3 = ax3.bar(x + w, dense_vals, width=w, color="#dc2626", edgecolor="#111111", lw=0.7, label="BGE-large + BM25 Baseline")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)

    ax3.text(
        0.44,
        0.83,
        "Untouched Inter-Sibling Flips:\n• Q-Space SafeFork: 0.000%\n• EdTM Sinkhorn OT: 0.63%–1.06%\n• Unconstrained Shared: 1.93%",
        transform=ax3.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats)
    ax3.set_ylim(0.0, 1.12)
    ax3.set_ylabel("Held-Out Test Average Precision")
    ax3.set_title("C. Codebook Surgery Ops (Split / Merge / Exclude)")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)
    ax3.legend(loc="upper left", fontsize=7.4, frameon=True)

    fig.tight_layout(pad=1.2)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "fig2_imperfect_seeds_and_noise_robustness.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3() -> Path:
    d4 = json.loads((EXT_DIR / "exp4_scale_and_backbone.json").read_text())
    d5 = json.loads((EXT_DIR / "exp5_bert_vs_jev.json").read_text())
    s4b = d4["stage4b_bills_1200_scaleup"]
    a36 = d5["all_36_topics_r3"]
    l16 = d5["ladder_16_topics_r3"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.95), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Cross-Encoder Sensor Ladder (DeBERTa-v3 -> ModernBERT -> Jeff-4B -> Jeff-12B vs BGE+BM25) ---
    groups = [
        "All 36 Topics\n(15 Clicks Macro-AP)",
        "16-Topic 4-Encoder Ladder\n(OHSUMED + 20NG AP)",
    ]
    x = np.arange(len(groups))
    w = 0.15

    v_bge  = [a36["bge_bm25_l2logreg"]["r3_ap"]["mean"], l16["bge_bm25_l2logreg_0.34b"]["r3_ap"]["mean"]]
    v_deb  = [a36["deberta_v3_large_calibrated"]["round_ap"]["3"]["mean"], l16["deberta_v3_large_0.44b"]["round_ap"]["3"]["mean"]]
    v_mb   = [a36["modernbert_large_calibrated"]["round_ap"]["3"]["mean"], l16["modernbert_large_0.40b"]["round_ap"]["3"]["mean"]]
    v_j4b  = [np.nan, l16["jeff_qwen_4b"]["round_ap"]["3"]["mean"]]
    v_j12b = [a36["jeff_12b"]["round_ap"]["3"]["mean"], l16["jeff_gemma_12b"]["round_ap"]["3"]["mean"]]

    # Plot bars cleanly
    b_bge = ax1.bar(x - 2 * w, v_bge, width=w, color="#dc2626", edgecolor="#111111", lw=0.7, label="BGE-large + BM25 (0.34B, No Q-Basis)")
    b_deb = ax1.bar(x - 1 * w, v_deb, width=w, color="#f59e0b", edgecolor="#111111", lw=0.7, label="Q-Space + DeBERTa-v3-large NLI (0.44B)")
    b_mb  = ax1.bar(x + 0 * w, v_mb,  width=w, color="#3b82f6", edgecolor="#111111", lw=0.7, label="Q-Space + ModernBERT-large NLI (0.40B)")
    b_j4  = ax1.bar([x[1] + 1 * w], [v_j4b[1]], width=w, color="#0d9488", edgecolor="#111111", lw=0.7, label="Q-Space + Jeff-4B Cross-Encoder (4.0B)")
    b_j12 = ax1.bar([x[0] + 1 * w, x[1] + 2 * w], v_j12b, width=w, color="#1d4ed8", edgecolor="#111111", lw=0.7, label="Q-Space + Jeff-12B Cross-Encoder (12B)")

    for bars in (b_bge, b_deb, b_mb, b_j4, b_j12):
        for b in bars:
            h = b.get_height()
            if not np.isnan(h):
                ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.011, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if h > 0.67 else "normal")

    ax1.annotate(
        "+0.052 AP over BGE+BM25\n(p = 0.0028, 0.035 ECE)",
        xy=(x[0] + 0 * w, v_mb[0]),
        xytext=(-0.38, 0.815),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.1),
        fontsize=7.8,
        fontweight="bold",
        color="#1d4ed8",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0.42, 0.96)
    ax1.set_ylabel("Held-Out Test Macro-AP at 15 Clicks")
    ax1.set_title("A. Cross-Encoder Sensor Ladder (0.4B NLI → 4B → 12B)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.3, frameon=True)

    # --- Panel B: Interactive Single-Topic Round Latency vs Corpus Size N (up to 18,643 Full Congress) ---
    lat_map = s4b["interactive_latency_scaling_by_N"]
    ns = sorted(int(k) for k in lat_map.keys())
    prop_ms = [lat_map[str(n)]["proposed_cpu_round_ms"] for n in ns]
    lloom_ms = [lat_map[str(n)]["lloom_single_topic_gpu_round_ms"] for n in ns]

    ax2.plot(ns, prop_ms, color="#1f6feb", marker="o", lw=2.4, label="Proposed Q-Space (CPU Update, 0 Encoder Calls)")
    ax2.plot(ns, lloom_ms, color="#0d9488", marker="P", lw=2.2, linestyle="--", label="LLooM 1-Topic Rewrite + Re-Score (A100 GPU)")
    ax2.axhline(100.0, color="#64748b", linestyle=":", lw=1.2, label="100 ms Interactive Perception Threshold")

    for n_val, p_m, l_m in zip([ns[0], ns[1], ns[-1]], [prop_ms[0], prop_ms[1], prop_ms[-1]], [lloom_ms[0], lloom_ms[1], lloom_ms[-1]]):
        ax2.annotate(f"{p_m:.1f} ms", xy=(n_val, p_m), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#1f6feb")
        ax2.annotate(f"{l_m/1000.0:.0f} s", xy=(n_val, l_m), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.0, color="#0d9488")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Held-Out Corpus Size N (Documents, log scale)")
    ax2.set_ylabel("Interactive Round Update Latency (ms, log scale)")
    ax2.set_title("B. Interactive Latency up to Full Congress (18.6k Bills)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="center left", fontsize=7.6, frameon=True)

    fig.tight_layout(pad=1.3)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "fig3_backbone_portability_and_bills_scaleup.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _setup_style()
    f1 = make_fig1()
    f_lc, f_cal = make_clean_core_curves()
    f2 = make_fig2()
    f3 = make_fig3()
    PAPER_FIGS_DIR.mkdir(parents=True, exist_ok=True)
    for p in (f1, f_lc, f_cal, f2, f3):
        shutil.copy2(p, PAPER_FIGS_DIR / p.name)
        print(f"Wrote {p} -> synced {PAPER_FIGS_DIR / p.name}")


if __name__ == "__main__":
    main()
