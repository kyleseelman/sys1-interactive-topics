"""Mandatory Baseline #1: Static Dense Embeddings (`BAAI/bge-large-en-v1.5`) + BM25 L2-Logistic & Rocchio Probes.

This is the CRITICAL KILL BASELINE:
  - Uses precomputed 1024-dim L2-normalized `BAAI/bge-large-en-v1.5` embeddings + fit-only Okapi BM25
    query scores + fit-only BM25-weighted lexical term vectors.
  - Fit on the EXACT SAME `5r` feedback clicks per round `r = 1..5` (and identical zero-shot seed at `r = 0`).
  - Prior-anchored L2-Logistic Regression (`Dense+BM25-L2LogReg`):
      Minimizes BCE on the `5r` clicked docs + L2 penalty `0.5 * reg_c_inv * ||w - w_0||_2^2` around the
      zero-shot hybrid query weight vector `w_0`, so it NEVER degenerates even when a 5-click round has 0
      positives, and smoothly transitions to a full discriminative hyperplane in 1024-d BGE + BM25 space!
      Also calibrates corpus-wide intercept on unlabeled `fit` via the exact same Horvitz-Thompson posterior
      prevalence rule so ECE is as strong and fair as possible!
  - Also implements `Dense+BM25-Rocchio` (classic Rocchio prototype update in hybrid BGE + BM25 lexical space).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .sys1_method import (
    _calibrate_intercept_on_unlabeled_fit,
    ht_prevalence_posterior,
    logit,
    sigmoid,
)


@dataclass
class DenseBM25Hyperparams:
    hyb_dense_weight: float = 0.65
    lex_scale: float = 0.50
    query_feat_scale: float = 0.60
    l2_reg: float = 1.0
    ht_likelihood_eta: float = 0.0
    bias_reg: float = 0.25
    prior_pseudo_count: float = 6.0
    rocchio_pos: float = 0.80
    rocchio_neg: float = 0.35


def _zscore_fit(x: np.ndarray, ref_fit: np.ndarray) -> np.ndarray:
    mu = float(np.mean(ref_fit))
    sd = float(np.std(ref_fit))
    return (x - mu) / (sd if sd > 1e-8 else 1.0)


def build_hybrid_topic_features(
    eb_cache: dict[str, np.ndarray],
    split: str,
    topic_idx: int,
    hp: DenseBM25Hyperparams,
) -> tuple[np.ndarray, np.ndarray]:
    """Build hybrid feature matrix `Phi [N, 2 + D_dense + V_lex]` and prior anchor `w0` for topic `topic_idx`."""
    fit_dense = eb_cache["fit_dense"]
    fit_lex = eb_cache["fit_lex"]
    fit_bm25 = eb_cache["fit_bm25_q"][:, topic_idx]
    q_vec = eb_cache["query_dense"][topic_idx]  # [1024]

    sp_dense = eb_cache[f"{split}_dense"]
    sp_lex = eb_cache[f"{split}_lex"]
    sp_bm25 = eb_cache[f"{split}_bm25_q"][:, topic_idx]

    fit_cos = fit_dense @ q_vec
    sp_cos = sp_dense @ q_vec

    z_cos = _zscore_fit(sp_cos, fit_cos) * hp.query_feat_scale
    z_bm25 = _zscore_fit(sp_bm25, fit_bm25) * hp.query_feat_scale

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
    # Zero-shot hybrid query prior direction
    w0[0] = hp.hyb_dense_weight / max(hp.query_feat_scale, 1e-4)
    w0[1] = (1.0 - hp.hyb_dense_weight) / max(hp.query_feat_scale, 1e-4)
    w0[2 : 2 + D] = 0.5 * q_vec.astype(np.float64)
    return Phi, w0


def fit_predict_dense_bm25_l2logreg(
    eb_cache: dict[str, np.ndarray],
    eval_split: str,
    topic_idx: int,
    clicks: list[dict],
    T_topics: int,
    hp: DenseBM25Hyperparams,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit prior-anchored L2-Logistic Probe on `5r` clicks via dual/woodbury or L-BFGS/Newton and score `eval_split`."""
    Phi_fit, w0 = build_hybrid_topic_features(eb_cache, "fit", topic_idx, hp)
    Phi_eval = Phi_fit if eval_split == "fit" else build_hybrid_topic_features(eb_cache, eval_split, topic_idx, hp)[0]

    prior_prev = 1.0 / (T_topics + 1.0)
    ones_fit = np.ones(len(Phi_fit), dtype=np.float64)

    if len(clicks) == 0:
        lin_fit = (Phi_fit @ w0).astype(np.float64)
        b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, ones_fit, prior_prev)
        lin_eval = b_star + (Phi_eval @ w0).astype(np.float64)
        return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)

    d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    Xn = Phi_fit[d_idx].astype(np.float64)  # [n, P] where n <= 25, P ~ 4500!
    n = len(y)

    # EXACT DUAL / REresenter THEOREM TRICK!
    # Because `w - w0 = Xn^T alpha` at ANY stationary point of `sum_i BCE(y_i, b + w^T x_i) + (lam/2)||w - w0||_2^2`,
    # solving in `alpha in R^n` + `b in R` (`n <= 25`!) is 100% MATHEMATICALLY EXACT for P = 5,000 dimensions
    # and runs in 0.1 milliseconds via Newton's method on an (n+1) x (n+1) Gram matrix `K = Xn @ Xn.T`!!
    K = Xn @ Xn.T  # [n, n]
    s0_n = Xn @ w0  # [n]
    if hp.ht_likelihood_eta > 0.0 and all("stratum" in c and "stratum_size" in c for c in clicks):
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
    lin_fit = (Phi_fit @ w_star).astype(np.float64)
    b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, ones_fit, target_prev)

    lin_eval = b_star + (Phi_eval @ w_star).astype(np.float64)
    probs_eval = sigmoid(lin_eval)
    return probs_eval.astype(np.float32), lin_eval.astype(np.float32)


def fit_predict_dense_bm25_rocchio(
    eb_cache: dict[str, np.ndarray],
    eval_split: str,
    topic_idx: int,
    clicks: list[dict],
    T_topics: int,
    hp: DenseBM25Hyperparams,
) -> tuple[np.ndarray, np.ndarray]:
    """Classic Rocchio vector feedback in hybrid `BAAI/bge-large-en-v1.5` + fit-only BM25 space."""
    Phi_fit, w0 = build_hybrid_topic_features(eb_cache, "fit", topic_idx, hp)
    Phi_eval = Phi_fit if eval_split == "fit" else build_hybrid_topic_features(eb_cache, eval_split, topic_idx, hp)[0]
    prior_prev = 1.0 / (T_topics + 1.0)
    ones_fit = np.ones(len(Phi_fit), dtype=np.float64)

    if len(clicks) == 0:
        lin_fit = (Phi_fit @ w0).astype(np.float64)
        b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, ones_fit, prior_prev)
        lin_eval = b_star + (Phi_eval @ w0).astype(np.float64)
        return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)

    d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    Xn = Phi_fit[d_idx].astype(np.float64)
    pos_m = y > 0.5
    neg_m = ~pos_m
    mu_p = Xn[pos_m].mean(axis=0) if np.any(pos_m) else np.zeros_like(w0)
    mu_n = Xn[neg_m].mean(axis=0) if np.any(neg_m) else np.zeros_like(w0)
    w_roc = w0 + hp.rocchio_pos * mu_p - hp.rocchio_neg * mu_n

    target_prev = ht_prevalence_posterior(clicks, prior_prev, hp.prior_pseudo_count)
    lin_fit = (Phi_fit @ w_roc).astype(np.float64)
    b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, ones_fit, target_prev)
    lin_eval = b_star + (Phi_eval @ w_roc).astype(np.float64)
    return sigmoid(lin_eval).astype(np.float32), lin_eval.astype(np.float32)
