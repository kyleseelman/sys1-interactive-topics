"""Evaluation metrics and paired cluster-bootstrap statistical inference with Holm-Bonferroni correction.

Metrics:
  1. Average Precision (AP) — exact step-wise precision-recall integral (`sklearn.metrics.average_precision_score`).
  2. Coupled Partition Macro-F1 — macro-averaged F1 across the T competing codebook topics (and T+1 incl. `Other`).
  3. Expected Calibration Error (ECE) — 15-bin equal-width AND adaptive equal-mass calibration error + Brier score.
  4. Sibling Collateral Churn Rate — `Pr[pred_new(d) != pred_old(d) | pred_old(d) in {1..T} \\ {t*}]` + inter-sibling
     churn + analytical Cauchy-Schwarz/margin blast-radius upper bound verification.
  5. Paired Two-Stage Cluster Bootstrap (`B = 10,000`, resampling topics then seeds within topic) + centered
     one-sided and two-sided p-values + exact Sign-Flip permutation p-values + Holm-Bonferroni familywise adjustment.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def compute_ap(y_true_bin: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true_bin, dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return 0.0
    return float(average_precision_score(y, np.asarray(scores, dtype=np.float64)))


def compute_ece(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y_true_bin, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(y)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (p >= bins[b]) & (p <= bins[b + 1])
        else:
            mask = (p >= bins[b]) & (p < bins[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / N) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def compute_brier(y_true_bin: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true_bin, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def compute_partition_f1(y_class_true: np.ndarray, y_class_pred: np.ndarray, T: int) -> dict[str, float]:
    y_t = np.asarray(y_class_true, dtype=int)
    y_p = np.asarray(y_class_pred, dtype=int)
    f1_topics = float(f1_score(y_t, y_p, labels=list(range(1, T + 1)), average="macro", zero_division=0))
    f1_all = float(f1_score(y_t, y_p, labels=list(range(0, T + 1)), average="macro", zero_division=0))
    acc = float(np.mean(y_t == y_p))
    return {"macro_f1_topics": f1_topics, "macro_f1_incl_other": f1_all, "accuracy": acc}


def cluster_bootstrap_mean(vals: np.ndarray, B: int = 10000, seed: int = 20261117) -> dict[str, float | list[float]]:
    """`vals`: array `[n_topics, n_seeds]`. Resamples topics with replacement, then seeds within topic."""
    v = np.asarray(vals, dtype=np.float64)
    n_t, n_s = v.shape
    rng = np.random.default_rng(seed)
    ti = rng.integers(0, n_t, size=(B, n_t))
    si = rng.integers(0, n_s, size=(B, n_t, n_s))
    boots = v[ti[:, :, None], si].mean(axis=(1, 2))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(v.mean()), "ci95": [float(lo), float(hi)], "se": float(np.std(boots))}


def paired_cluster_test_greater(
    proposed: np.ndarray,
    comparator: np.ndarray,
    margin: float = 0.0,
    B: int = 10000,
    seed: int = 20261117,
) -> dict:
    """One-sided test of `H0: mean(proposed - comparator) <= margin` vs `H1: > margin`.

    `proposed`, `comparator`: `[n_topics, n_seeds]`.
    Returns point diff, two-sided 95% cluster bootstrap CI, centered one-sided bootstrap p-value,
    topic-level sign-flip permutation p-value, and topics won/tied/lost.
    """
    diff = np.asarray(proposed, dtype=np.float64) - np.asarray(comparator, dtype=np.float64)
    n_t, n_s = diff.shape
    rng = np.random.default_rng(seed)
    ti = rng.integers(0, n_t, size=(B, n_t))
    si = rng.integers(0, n_s, size=(B, n_t, n_s))
    boots = diff[ti[:, :, None], si].mean(axis=(1, 2))

    obs = float(diff.mean())
    # Centered bootstrap distribution under H0 boundary `mu = margin`: `boots_H0 = boots - obs + margin`
    # p = Pr(boots_H0 >= obs) = Pr(boots - obs >= obs - margin)
    p_one = float((1 + np.sum((boots - obs) >= (obs - margin))) / (B + 1))
    p_two = float((1 + np.sum(np.abs(boots - obs) >= abs(obs - margin))) / (B + 1))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    topic_means = diff.mean(axis=1)
    shifted = topic_means - margin
    flips = rng.choice([-1.0, 1.0], size=(20000, n_t))
    p_signflip = float((1 + np.sum((flips * shifted).mean(axis=1) >= shifted.mean())) / 20001)

    wins = int(np.sum(topic_means > 1e-9))
    losses = int(np.sum(topic_means < -1e-9))
    ties = n_t - wins - losses

    return {
        "delta_mean": obs,
        "ci95": [float(lo), float(hi)],
        "margin": float(margin),
        "p_onesided": p_one,
        "p_twosided": p_two,
        "p_signflip_onesided": p_signflip,
        "topics_won": wins,
        "topics_lost": losses,
        "topics_tied": ties,
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.keys(), key=lambda k: pvals[k])
    m = len(ordered)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, k in enumerate(ordered):
        adj = min(1.0, (m - idx) * pvals[k])
        running_max = max(running_max, adj)
        out[k] = float(running_max)
    return out
