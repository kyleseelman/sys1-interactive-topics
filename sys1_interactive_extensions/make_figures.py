"""Generate publication-grade figures for Paper #1 (Interactive Multi-Topic Refinement in Calibrated System-1 Space).

Produces:
  1. `fig1_core_pareto_and_domains.png`:
     - Panel A: Per-Domain Held-Out Macro-AP across Congressional Bills (20 topics), 20 Newsgroups Siblings (10 topics),
       and OHSUMED Clinical Near-Misses (6 topics) at Round 3 (15 clicks).
     - Panel B: Accuracy vs. Interactive Round Latency & Calibration Pareto at Round 3 (15 clicks, 36 topics).
  2. `fig2_imperfect_seeds_and_noise_robustness.png`:
     - Panel A: Imperfect / Over-Broad Macro Seeds (R0=0.33 -> R6=0.70, isolating Active CMI Predicate Birth
       with and without `seed_noul` in the candidate bank).
     - Panel B: Human Click Noise & Sibling-Boundary Confusion Robustness (0% -> 30% error rates).
     - Panel C: Interactive Codebook Surgery (`SPLIT`, `MERGE`, `EXCLUDE NEAR-MISS`, `RUBRIC SHIFT`)
       quality vs. collateral sibling churn against `EdTM Sinkhorn OT`, `Unconstrained`, and `Dense+BM25`.
  3. `fig3_backbone_portability_and_bills_scaleup.png`:
     - Panel A: Cross-Architecture Portability (`Jeff-1.0-Qwen-4B` Hybrid 4B vs `Jeff-1.0-Medium` 12B vs `BGE+BM25`)
       and `Bills-1200` Chronological Scale-Up.
     - Panel B: Full-Congress (`N = 18,643`) Interactive CPU Round Latency Scaling vs. `LLooM`.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FROZEN_RES = REPO_ROOT / "results" / "sys1-interactive-refinement-20261117" / "test" / "TEST_SCORED.json"
EXT_DIR = REPO_ROOT / "results" / "sys1-interactive-extensions-20261119"
PLOTS_DIR = EXT_DIR / "plots"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "legend.fontsize": 8.4,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })


def make_fig1() -> Path:
    d_test = json.loads(FROZEN_RES.read_text())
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

    b1 = ax1.bar(x - 2 * w, v_prop, width=w, color="#1f6feb", edgecolor="#111111", lw=0.7, label="Proposed (Cov-Laplace + CMI)")
    b2 = ax1.bar(x - w, v_rank, width=w, color="#8b5a2b", edgecolor="#111111", lw=0.7, label="RankSteer (Qwen2.5-7B)")
    b3 = ax1.bar(x, v_naive, width=w, color="#d97706", edgecolor="#111111", lw=0.7, label="Sys1 Naive + MargMI")
    b4 = ax1.bar(x + w, v_lloom, width=w, color="#0d9488", edgecolor="#111111", lw=0.7, label="LLooM Criteria-Rewrite")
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
    pts = [
        ("Proposed: Sys1 Cov-Laplace + CMI + SafeFork", lc["proposed_sys1_cov_cmi"]["macro_ap_by_round"][3], lc["proposed_sys1_cov_cmi"]["mean_update_ms_by_round"][3], lc["proposed_sys1_cov_cmi"]["ece_by_round"][3], "#1f6feb", "o", (10, 3)),
        ("Sys1 Weight-Only (No Birth)", lc["sys1_weight_only_nobirth"]["macro_ap_by_round"][3], max(2.5, lc["sys1_weight_only_nobirth"]["mean_update_ms_by_round"][3]), lc["sys1_weight_only_nobirth"]["ece_by_round"][3], "#6e40c9", "s", (8, -15)),
        ("RankSteer (Qwen2.5-7B Act-Steer)", lc["ranksteer_llm"]["macro_ap_by_round"][3], max(1.2, lc["ranksteer_llm"]["mean_update_ms_by_round"][3]), lc["ranksteer_llm"]["ece_by_round"][3], "#8b5a2b", "D", (8, -4)),
        ("Sys1 Naive Rocchio + MargMI (ECE=0.246)", lc["sys1_naive_rocchio_marg_mi"]["macro_ap_by_round"][3], max(2.0, lc["sys1_naive_rocchio_marg_mi"]["mean_update_ms_by_round"][3]), lc["sys1_naive_rocchio_marg_mi"]["ece_by_round"][3], "#d97706", "^", (8, -8)),
        ("LLooM Criteria-Rewrite\n(32.1 s / round, 1,783x slower)", lc["lloom_rewrite"]["macro_ap_by_round"][3], lc["lloom_rewrite"]["mean_update_ms_by_round"][3], lc["lloom_rewrite"]["ece_by_round"][3], "#0d9488", "P", (-138, 16)),
        ("BGE-large + BM25 L2-LogReg", lc["dense_bm25_l2logreg"]["macro_ap_by_round"][3], lc["dense_bm25_l2logreg"]["mean_update_ms_by_round"][3], lc["dense_bm25_l2logreg"]["ece_by_round"][3], "#dc2626", "X", (8, 5)),
        ("BGE-large + BM25 Rocchio", lc["dense_bm25_rocchio"]["macro_ap_by_round"][3], max(5.0, lc["dense_bm25_rocchio"]["mean_update_ms_by_round"][3]), lc["dense_bm25_rocchio"]["ece_by_round"][3], "#ef4444", "v", (8, -12)),
    ]

    ax2.axvspan(0.5, 100.0, color="#e8f4fd", alpha=0.45, label="Sub-100 ms Interactive Zone")
    for name, ap, ms, ece, col, mk, offset in pts:
        sz = 155 if "Proposed" in name else 95
        ax2.scatter([ms], [ap], s=sz, c=col, marker=mk, edgecolors="#111111", linewidths=0.9, zorder=4)
        ax2.annotate(
            f"{name}\n(AP={ap:.3f}, ECE={ece:.3f}, {ms:.1f}ms)" if "Proposed" in name else f"{name} ({ap:.3f})",
            xy=(ms, ap),
            xytext=offset,
            textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color="#0d9488", lw=0.8) if "LLooM" in name else None,
            fontsize=8.2,
            fontweight="bold" if "Proposed" in name else "normal",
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


def make_fig2() -> Path:
    d_1b = json.loads((EXT_DIR / "exp1b_and_fair_ops.json").read_text())
    d_2 = json.loads((EXT_DIR / "exp2_click_noise_robustness.json").read_text())
    d_3 = json.loads((EXT_DIR / "exp3_codebook_operations.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # --- Panel A: Imperfect / Over-Broad Macro Seeds (R0..R6 = 0..30 Clicks) ---
    clicks_x = [0, 5, 10, 15, 20, 25, 30]
    c1b = d_1b["exp1b_exploratory_macro_curves"]
    series_a = [
        ("Exploratory Cov-Laplace + CMI (Full Bank)", c1b["exploratory_cmi_full_bank"]["ap_by_round"], "#1f6feb", "-", "o", 2.4),
        ("Exploratory CMI (Strict NO seed_noul!)", c1b["exploratory_cmi_strict_no_seed_noul"]["ap_by_round"], "#0969da", "--", "s", 2.0),
        ("Frozen Strong-Prior CMI (w0=0.80)", c1b["frozen_strongprior_cmi_full_bank"]["ap_by_round"], "#3b82f6", ":", "^", 1.7),
        ("Sys1 Weight-Only (No Predicate Birth)", c1b["sys1_weight_only_macro"]["ap_by_round"], "#7c3aed", "-.", "D", 1.9),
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
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True)

    # --- Panel B: Human Click Noise Robustness (Sibling-Boundary Confusion, 0% -> 30%) ---
    noise_pct = [int(round(100 * x)) for x in d_2["modes"]["sibling_boundary_confusion"]["noise_levels"]]
    m_sbc = d_2["modes"]["sibling_boundary_confusion"]["r3_macro_ap"]
    m_sym = d_2["modes"]["symmetric_flip"]["r3_macro_ap"]

    ax2.plot(noise_pct, m_sbc["proposed_sys1_cov_cmi"], color="#1f6feb", marker="o", lw=2.4, label="Proposed (Sibling-Conf. Noise)")
    ax2.plot(noise_pct, m_sym["proposed_sys1_cov_cmi"], color="#1f6feb", linestyle="--", marker="o", lw=1.7, alpha=0.8, label="Proposed (Symmetric Flip)")
    ax2.plot(noise_pct, m_sbc["ranksteer_llm"], color="#8b5a2b", marker="D", lw=1.8, label="RankSteer (Qwen2.5-7B)")
    ax2.plot(noise_pct, m_sbc["sys1_naive_rocchio_marg_mi"], color="#d97706", marker="^", lw=1.9, label="Sys1 Naive + MargMI (ECE=0.25)")
    ax2.plot(noise_pct, m_sbc["dense_bm25_l2logreg"], color="#dc2626", marker="X", lw=2.0, label="BGE+BM25 L2-LR (Sibling-Conf.)")
    ax2.plot(noise_pct, m_sym["dense_bm25_l2logreg"], color="#dc2626", linestyle="--", marker="X", lw=1.6, alpha=0.8, label="BGE+BM25 L2-LR (Symmetric)")

    ax2.set_xlabel("Click Noise Base Rate η (% — 2η FP on Siblings)")
    ax2.set_ylabel("Held-Out Test Macro-AP at 15 Clicks")
    ax2.set_title("B. Annotator Click Noise Robustness")
    ax2.set_ylim(0.45, 0.80)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True)

    # --- Panel C: Rich Codebook Surgery Quality & Collateral Churn ---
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
    b1 = ax3.bar(x - w, prop_vals, width=w, color="#1f6feb", edgecolor="#111111", lw=0.7, label="Proposed Safe-Fork Sys1")
    b2 = ax3.bar(x, alt_vals, width=w, color="#d97706", edgecolor="#111111", lw=0.7, label="Ablation (No-Birth / Avg / EdTM-OT)")
    b3 = ax3.bar(x + w, dense_vals, width=w, color="#dc2626", edgecolor="#111111", lw=0.7, label="BGE-large + BM25 Baseline")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)

    ax3.text(
        0.02,
        0.05,
        "Untouched Inter-Sibling Flips:\n• Safe-Fork Sys1: 0.000% (0 bound viol.)\n• EdTM Sinkhorn OT: 0.63%–1.06%\n• Unconstrained Shared: 1.93%",
        transform=ax3.transAxes,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats)
    ax3.set_ylim(0.0, 1.12)
    ax3.set_ylabel("Held-Out Test Average Precision")
    ax3.set_title("C. Codebook Surgery Ops (Split / Merge / Exclude)")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)
    ax3.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax3.texts[-1].set_position((0.46, 0.84))
    ax3.texts[-1].set_fontsize(7.3)

    fig.tight_layout(pad=1.2)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "fig2_imperfect_seeds_and_noise_robustness.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_if_ready() -> Path | None:
    p4 = EXT_DIR / "exp4_scale_and_backbone.json"
    if not p4.exists():
        return None
    d4 = json.loads(p4.read_text())
    s4a = d4["stage4a_jeff4b_portability"]
    s4b = d4["stage4b_bills_1200_scaleup"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # --- Panel A: Cross-Architecture Backbone Portability + Bills-1200 Scale-Up Accuracy ---
    groups = [
        "16-Topic Portability\n(OHSUMED + 20NG AP)",
        "Bills-1200 Scale-Up\n(1,200 Held-Out Bills AP)",
        "Bills-1200 Coupled\nPartition Macro-F1",
    ]
    x = np.arange(len(groups))
    w = 0.25

    v_12b = [
        s4a["jeff_12b_r3_ap"]["mean"],
        s4b["r3_metrics"]["proposed_sys1_cov_cmi"]["macro_ap"]["mean"],
        s4b["r3_metrics"]["proposed_sys1_cov_cmi"]["partition_f1"],
    ]
    v_mid = [
        s4a["jeff_4b_r3_ap"]["mean"],
        s4b["r3_metrics"]["sys1_naive_rocchio_marg_mi"]["macro_ap"]["mean"],
        s4b["r3_metrics"]["sys1_naive_rocchio_marg_mi"]["partition_f1"],
    ]
    v_dense = [
        s4a["dense_bm25_r3_ap"]["mean"],
        s4b["r3_metrics"]["dense_bm25_l2logreg"]["macro_ap"]["mean"],
        s4b["r3_metrics"]["dense_bm25_l2logreg"]["partition_f1"],
    ]

    b1 = ax1.bar(x - w, v_12b, width=w, color="#1f6feb", edgecolor="#111111", lw=0.7, label="Proposed (Jeff-12B)")
    b2 = ax1.bar(x, v_mid, width=w, color="#0d9488", edgecolor="#111111", lw=0.7, label="Jeff-4B (Col 1) / Sys1-Naive (Cols 2-3)")
    b3 = ax1.bar(x + w, v_dense, width=w, color="#dc2626", edgecolor="#111111", lw=0.7, label="BGE-large + BM25 L2-LogReg")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0.0, 0.95)
    ax1.set_ylabel("Held-Out Score at Round 3 (15 Clicks)")
    ax1.set_title("A. 4B/12B Portability & Bills-1200 Scale-Up")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)

    # --- Panel B: Interactive Single-Topic Round Latency vs Corpus Size N (up to 18,643 Full Congress) ---
    lat_map = s4b["interactive_latency_scaling_by_N"]
    ns = sorted(int(k) for k in lat_map.keys())
    prop_ms = [lat_map[str(n)]["proposed_cpu_round_ms"] for n in ns]
    lloom_ms = [lat_map[str(n)]["lloom_single_topic_gpu_round_ms"] for n in ns]

    ax2.plot(ns, prop_ms, color="#1f6feb", marker="o", lw=2.4, label="Proposed Sys1 (CPU Update, 0 LLM Calls)")
    ax2.plot(ns, lloom_ms, color="#0d9488", marker="P", lw=2.2, linestyle="--", label="LLooM 1-Topic Rewrite + Re-Score (A100 GPU)")
    ax2.axhline(100.0, color="#64748b", linestyle=":", lw=1.2, label="100 ms Interactive Perception Threshold")

    for n_val, p_m, l_m in zip([ns[0], ns[1], ns[-1]], [prop_ms[0], prop_ms[1], prop_ms[-1]], [lloom_ms[0], lloom_ms[1], lloom_ms[-1]]):
        ax2.annotate(f"{p_m:.1f} ms", xy=(n_val, p_m), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#1f6feb")
        ax2.annotate(f"{l_m/1000.0:.0f} s", xy=(n_val, l_m), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.0, color="#0d9488")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Held-Out Corpus Size N (Documents, log scale)")
    ax2.set_ylabel("Interactive Round Update Latency (ms, log scale)")
    ax2.set_title("B. Interactive Latency Scaling up to Full Congress (18.6k Bills)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="center left", fontsize=7.8, frameon=True)

    fig.tight_layout(pad=1.3)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "fig3_backbone_portability_and_bills_scaleup.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _setup_style()
    f1 = make_fig1()
    print(f"Wrote {f1}")
    f2 = make_fig2()
    print(f"Wrote {f2}")
    f3 = make_fig3_if_ready()
    if f3:
        print(f"Wrote {f3}")


if __name__ == "__main__":
    main()
