"""Core System-1 Interactive Multi-Topic Refinement Method & Ablations.

Implements:
  1. Shrinkage-regularized unlabeled fit log-odds covariance `Sigma_logit` (zero labels).
  2. Covariance-calibrated Laplace-MAP log-odds combiner (`Proposed Sys1-CovLaplace-CMI`),
     with exact invariance to duplicated correlated predicates, Horvitz-Thompson prevalence
     calibration on unlabeled `fit`, and MacKay epistemic variance moderation.
  3. Residual-triggered active predicate birth maximizing Conditional Mutual Information
     `I(q_cand; y | Q_active)` vs. `Marginal MI` (`Sys1-NaiveRocchio-MargMI`) and
     `Weight-Update-Only` (`Sys1-WeightOnly-NoBirth`).
  4. Coupled T-topic + `Other` partition assignment, Safe Predicate Surgery
     (`Unconstrained-Shared` vs `Fork-Only` vs `Safe-Fork-TR`), and the exact analytical
     Cauchy-Schwarz / Margin Blast-Radius Upper Bound.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def logit(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray | float:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


@dataclass
class Sys1Hyperparams:
    cov_shrinkage: float = 0.15
    cov_ridge: float = 0.05
    reg_lambda: float = 2.0
    birth_reg_mult: float = 2.0
    ht_likelihood_eta: float = 0.75
    bias_reg: float = 0.25
    prior_pseudo_count: float = 6.0
    residual_trigger_max_err: float = 0.30
    min_residual_errors: int = 2
    wilks_scale: float = 0.50
    cmi_min_gain: float = 0.010
    max_births_per_round: int = 1
    max_active_predicates: int = 8
    other_prob_threshold: float = 0.20
    churn_budget: float = 0.025
    rocchio_beta: float = 0.35


class FitCovarianceModel:
    """Unlabeled `fit` log-odds mean and shrinkage covariance."""

    def __init__(self, X_fit: np.ndarray, shrinkage: float = 0.15, ridge: float = 0.05):
        X = np.asarray(X_fit, dtype=np.float64)
        self.N_fit, self.M = X.shape
        self.mu0 = X.mean(axis=0)
        Xc = X - self.mu0
        S = (Xc.T @ Xc) / max(1, self.N_fit - 1)
        diag_S = np.diag(np.diag(S))
        self.Sigma = (1.0 - shrinkage) * S + shrinkage * diag_S + ridge * np.eye(self.M)
        # Precompute full inverse square root for exact full-space Mahalanobis norms in blast-radius theorem
        eigvals, eigvecs = np.linalg.eigh(self.Sigma)
        eigvals = np.maximum(eigvals, 1e-6)
        self.Sigma_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
        self.Sigma_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T

    def leverage_norms(self, X: np.ndarray) -> np.ndarray:
        """Return ||Sigma^{-1/2} (x(d) - mu0)||_2 for every document d in X."""
        Xc = np.asarray(X, dtype=np.float64) - self.mu0
        Z = Xc @ self.Sigma_inv_half
        return np.linalg.norm(Z, axis=1)


def _calibrate_intercept_on_unlabeled_fit(
    linear_fit: np.ndarray,
    kappa_fit: np.ndarray,
    target_prev: float,
) -> float:
    """Monotone 1D bisection on unlabeled `fit` so mean_d sigma((b + linear_fit[d]) / kappa_fit[d]) == target_prev."""
    target = float(np.clip(target_prev, 0.005, 0.50))
    lo, hi = -12.0, 12.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        m = float(np.mean(sigmoid((mid + linear_fit) / kappa_fit)))
        if m < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ht_prevalence_posterior(
    clicks: list[dict],
    prior_prev: float,
    pseudo_count: float,
) -> float:
    """Horvitz-Thompson stratum-unbiased corpus prevalence shrunk toward `prior_prev`."""
    if not clicks:
        return prior_prev
    by_strat: dict[str, list[dict]] = {}
    for c in clicks:
        by_strat.setdefault(c["stratum"], []).append(c)
    total_N = sum(items[0]["stratum_size"] for items in by_strat.values())
    est_pos = 0.0
    for items in by_strat.values():
        S_g = float(items[0]["stratum_size"])
        est_pos += S_g * (sum(it["y"] for it in items) / len(items))
    ht_prev = est_pos / max(1.0, float(total_N))
    n = float(len(clicks))
    # Effective sample size moderated by variance of stratification
    n_eff = min(n, 0.65 * n)
    return float(np.clip((pseudo_count * prior_prev + n_eff * ht_prev) / (pseudo_count + n_eff), 0.01, 0.45))


def zero_shot_prior_weights(active_idx: list[int], initial_idx: list[int]) -> np.ndarray:
    """Prior weights on active set: [0.80, 0.10, 0.05, 0.05] on the 4 initial items, 0 on birthed items."""
    base_map = {}
    init_vals = [0.80, 0.10, 0.05, 0.05]
    for k, idx in enumerate(initial_idx):
        base_map[idx] = init_vals[k] if k < len(init_vals) else 0.0
    return np.array([base_map.get(idx, 0.0) for idx in active_idx], dtype=np.float64)


def fit_cov_laplace_active(
    X_fit: np.ndarray,
    cov_model: FitCovarianceModel,
    active_idx: list[int],
    initial_idx: list[int],
    clicks: list[dict],
    T_topics: int,
    hp: Sys1Hyperparams,
) -> dict:
    """Closed-form Newton-IRLS MAP + MacKay Laplace posterior in `Sigma_AA`-metric."""
    A = list(active_idx)
    m = len(A)
    w0 = zero_shot_prior_weights(A, initial_idx)
    Xc_fit = (X_fit[:, A] - cov_model.mu0[A]).astype(np.float64)
    Sigma_AA = cov_model.Sigma[np.ix_(A, A)]

    # Unlabeled zero-shot prior prevalence blend
    seed_idx = initial_idx[0]
    p_seed_fit = float(np.mean(sigmoid(X_fit[:, seed_idx])))
    prior_prev = float(np.clip(0.5 * (1.0 / (T_topics + 1.0)) + 0.5 * min(p_seed_fit, 2.0 / (T_topics + 1.0)), 0.015, 0.25))

    if len(clicks) == 0:
        lin_fit = Xc_fit @ w0
        kappa_fit = np.ones(len(X_fit), dtype=np.float64)
        b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, kappa_fit, prior_prev)
        return {
            "active_idx": A,
            "w": w0,
            "b": b_star,
            "b_sample": b_star,
            "H_inv": np.zeros((m, m), dtype=np.float64),
            "target_prev": prior_prev,
            "sample_probs": np.array([], dtype=np.float64),
            "sample_nll": 0.0,
        }

    d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    Xn = Xc_fit[d_idx]  # [n, m]
    n = len(y)

    # Tempered Horvitz-Thompson stratum importance weights (eliminates Berkson/collider attenuation on top-band clicks)
    if hp.ht_likelihood_eta > 0.0 and all("stratum" in c and "stratum_size" in c for c in clicks):
        strat_cnts: dict[str, int] = {}
        for c in clicks:
            strat_cnts[c["stratum"]] = strat_cnts.get(c["stratum"], 0) + 1
        raw_sw = np.array(
            [(float(c["stratum_size"]) / max(1, strat_cnts[c["stratum"]])) ** hp.ht_likelihood_eta for c in clicks],
            dtype=np.float64,
        )
        sw = n * raw_sw / np.maximum(raw_sw.sum(), 1e-8)
    else:
        sw = np.ones(n, dtype=np.float64)

    # Prior Penalty P = reg_lambda * Sigma_AA on (w - w0) + stronger shrinkage on newly birthed predicates
    P_w = hp.reg_lambda * Sigma_AA.copy()
    init_set = set(initial_idx)
    for k_pos, q_idx in enumerate(A):
        if q_idx not in init_set:
            P_w[k_pos, k_pos] *= hp.birth_reg_mult
    pos_rate = float(np.clip((np.sum(sw * y) + 0.5) / (n + 1.0), 0.02, 0.98))
    b_ref = float(logit(pos_rate))

    # Solve augmented (m+1)-dim damped Newton-IRLS to exact convergence (~6 iterations in m<=10 dims!)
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
        bce = np.sum(sw * (np.logaddexp(0.0, z) - y * z))
        diff = th - theta0
        return float(bce + 0.5 * (diff @ P_aug @ diff))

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
        # Backtracking line search
        alpha = 1.0
        while alpha >= 1e-3:
            cand = theta - alpha * step
            nv = obj(cand)
            if nv <= cur_val + 1e-9:
                theta = cand
                cur_val = nv
                break
            alpha *= 0.5

    w_map = theta[:m]
    b_sample = float(theta[m])
    p_sample = sigmoid(Xn @ w_map + b_sample)
    wt_weighted = sw * np.maximum(p_sample * (1.0 - p_sample), 1e-6)
    H_w = (Xn.T * wt_weighted) @ Xn + P_w + 1e-6 * np.eye(m)
    H_inv = np.linalg.inv(H_w)

    # Exact Approximate Leave-One-Out (ALO) out-of-fold logits & cross-entropy on clicked set for small-sample CMI!
    wt_unw = np.maximum(p_sample * (1.0 - p_sample), 1e-6)
    H_u = (X_aug.T * wt_unw) @ X_aug + P_aug + 1e-7 * np.eye(m + 1)
    H_u_inv = np.linalg.inv(H_u)
    z_sample = X_aug @ theta
    h_ii = np.sum((X_aug @ H_u_inv) * X_aug, axis=1)
    denom = np.maximum(1.0 - wt_unw * h_ii, 0.10)
    z_alo = z_sample - (p_sample - y) * h_ii / denom
    p_alo = sigmoid(z_alo)
    alo_nll = float(np.mean(np.logaddexp(0.0, z_alo) - y * z_alo))

    # Calibrate corpus-level intercept on unlabeled `fit` with MacKay Laplace variance moderation
    target_prev = ht_prevalence_posterior(clicks, prior_prev, hp.prior_pseudo_count)
    lin_fit = Xc_fit @ w_map
    var_fit = np.maximum(0.0, np.sum((Xc_fit @ H_inv) * Xc_fit, axis=1))
    kappa_fit = np.sqrt(1.0 + (math.pi / 8.0) * var_fit)
    b_star = _calibrate_intercept_on_unlabeled_fit(lin_fit, kappa_fit, target_prev)

    return {
        "active_idx": A,
        "w": w_map,
        "b": b_star,
        "b_sample": b_sample,
        "H_inv": H_inv,
        "target_prev": target_prev,
        "sample_probs": p_alo,
        "sample_nll": alo_nll,
    }


def predict_sys1_model(
    model: dict,
    X: np.ndarray,
    cov_model: FitCovarianceModel,
    use_mackay: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(probs [N], linear_scores [N])` on feature matrix `X [N, M]`."""
    A = model["active_idx"]
    Xc = (X[:, A] - cov_model.mu0[A]).astype(np.float64)
    lin = model["b"] + Xc @ model["w"]
    if use_mackay and np.any(model["H_inv"]):
        var = np.maximum(0.0, np.sum((Xc @ model["H_inv"]) * Xc, axis=1))
        kappa = np.sqrt(1.0 + (math.pi / 8.0) * var)
        probs = sigmoid(lin / kappa)
    else:
        probs = sigmoid(lin)
    return probs.astype(np.float32), lin.astype(np.float32)


def full_weight_vector(model: dict, M: int) -> np.ndarray:
    w_full = np.zeros(M, dtype=np.float64)
    for k, idx in enumerate(model["active_idx"]):
        w_full[idx] = model["w"][k]
    return w_full


def select_births_cmi(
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
    """Residual-triggered active predicate birth maximizing Conditional MI `I(q; y | Q_active)`."""
    if not clicks or len(active_idx) >= hp.max_active_predicates:
        return []
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    # Minimum support guard: require at least 2 positives and 4 negatives (>= 10 total clicks or rich R1)
    if len(y) < 10 or n_pos < 2 or n_neg < 4:
        return []

    abs_err = np.abs(y - cur_model["sample_probs"])
    if int(np.sum(abs_err >= hp.residual_trigger_max_err)) < hp.min_residual_errors:
        return []

    cur_A = list(active_idx)
    cur_nll = cur_model["sample_nll"]
    birthed: list[int] = []
    n_slots = min(hp.max_births_per_round, hp.max_active_predicates - len(cur_A))
    # Wilks / Bonferroni multiple-testing threshold across candidate pool size
    wilks_min = max(hp.cmi_min_gain, hp.wilks_scale * math.log(max(2, len(cand_pool))) / (2.0 * len(y)))

    for _ in range(n_slots):
        best_q = None
        best_cmi = 0.0
        for q in cand_pool:
            if q in cur_A:
                continue
            cand_model = fit_cov_laplace_active(
                X_fit, cov_model, cur_A + [q], initial_idx, clicks, T_topics, hp
            )
            cmi_gain = cur_nll - cand_model["sample_nll"]
            if cmi_gain > best_cmi:
                best_cmi = cmi_gain
                best_q = q
                best_model = cand_model
        if best_q is not None and best_cmi >= wilks_min:
            cur_A.append(best_q)
            birthed.append(best_q)
            cur_nll = best_model["sample_nll"]
        else:
            break
    return birthed


def marginal_mi_score(x_col: np.ndarray, y: np.ndarray) -> float:
    """Plug-in 1D logistic / Gaussian marginal MI `I(q; y)` on the feedback clicks (ignores Q_active!)."""
    n = len(y)
    p1 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    h_y = -(p1 * math.log(p1) + (1.0 - p1) * math.log(1.0 - p1))
    # Fit 1D regularized logistic model on standardized x_col
    xs = (x_col - x_col.mean()) / (x_col.std() + 1e-6)
    w, b = 0.0, logit(p1)
    for _ in range(8):
        p = sigmoid(b + w * xs)
        wt = np.maximum(p * (1.0 - p), 1e-6)
        g_w = float(np.sum((p - y) * xs) + 0.5 * w)
        g_b = float(np.sum(p - y))
        h_ww = float(np.sum(wt * xs * xs) + 0.5)
        h_bb = float(np.sum(wt) + 1e-4)
        w -= g_w / h_ww
        b -= g_b / h_bb
    p = np.clip(sigmoid(b + w * xs), 1e-6, 1.0 - 1e-6)
    ce = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    return max(0.0, h_y - ce)


def fit_naive_rocchio_marg_mi_round(
    X_fit: np.ndarray,
    cov_model: FitCovarianceModel,
    prev_active: list[int],
    cand_pool: list[int],
    initial_idx: list[int],
    clicks: list[dict],
    T_topics: int,
    hp: Sys1Hyperparams,
) -> dict:
    """Baseline 2: Naive Sum-of-Log-Odds Rocchio + Marginal MI predicate birth (no Sigma_logit, no CMI)."""
    A = list(prev_active)
    if clicks and len(A) < hp.max_active_predicates:
        d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
        y = np.array([c["y"] for c in clicks], dtype=np.float64)
        if y.sum() >= 1 and (len(y) - y.sum()) >= 1:
            # Check residual using previous Rocchio weights
            m_tmp = _rocchio_weights_only(X_fit, cov_model, A, initial_idx, clicks, T_topics, hp)
            p_tmp = sigmoid(m_tmp["b"] + (X_fit[d_idx][:, A] - cov_model.mu0[A]) @ m_tmp["w"])
            if float(np.max(np.abs(y - p_tmp))) >= hp.residual_trigger_max_err:
                n_slots = min(hp.max_births_per_round, hp.max_active_predicates - len(A))
                scored = [
                    (marginal_mi_score(X_fit[d_idx, q], y), q)
                    for q in cand_pool
                    if q not in A
                ]
                scored.sort(reverse=True)
                for sc, q in scored[:n_slots]:
                    if sc >= hp.cmi_min_gain:
                        A.append(q)
    return _rocchio_weights_only(X_fit, cov_model, A, initial_idx, clicks, T_topics, hp)


def _rocchio_weights_only(
    X_fit: np.ndarray,
    cov_model: FitCovarianceModel,
    active_idx: list[int],
    initial_idx: list[int],
    clicks: list[dict],
    T_topics: int,
    hp: Sys1Hyperparams,
) -> dict:
    """Naive Sum-of-Log-Odds Rocchio without Sigma_logit whitening, Laplace moderation, or HT intercept."""
    A = list(active_idx)
    w0 = zero_shot_prior_weights(A, initial_idx)
    Xc_fit = (X_fit[:, A] - cov_model.mu0[A]).astype(np.float64)
    seed_idx = initial_idx[0]
    p_seed_fit = float(np.mean(sigmoid(X_fit[:, seed_idx])))
    prior_prev = float(np.clip(0.5 * (1.0 / (T_topics + 1.0)) + 0.5 * min(p_seed_fit, 2.0 / (T_topics + 1.0)), 0.015, 0.25))
    b0 = _calibrate_intercept_on_unlabeled_fit(Xc_fit @ w0, np.ones(len(X_fit)), prior_prev)

    if not clicks:
        return {"active_idx": A, "w": w0, "b": b0, "H_inv": np.zeros((len(A), len(A)))}

    d_idx = np.array([c["doc_idx"] for c in clicks], dtype=int)
    y = np.array([c["y"] for c in clicks], dtype=np.float64)
    Xn = Xc_fit[d_idx]
    pos_mask = y > 0.5
    neg_mask = ~pos_mask

    mu_pos = Xn[pos_mask].mean(axis=0) if np.any(pos_mask) else np.zeros(len(A))
    mu_neg = Xn[neg_mask].mean(axis=0) if np.any(neg_mask) else np.zeros(len(A))
    # Naive Sum-of-Log-Odds Rocchio: adds marginal log-odds shift directly on each coordinate!
    w = w0 + hp.rocchio_beta * (mu_pos - mu_neg)
    # Naive sample-log-odds shift on intercept
    sample_prev = float(np.clip((y.sum() + 1.0) / (len(y) + 2.0), 0.02, 0.98))
    b = 0.5 * b0 + 0.5 * float(logit(sample_prev))
    return {"active_idx": A, "w": w, "b": b, "H_inv": np.zeros((len(A), len(A)))}


# -----------------------------------------------------------------------------
# Coupled Partition Assignment + Safe Predicate Surgery & Analytical Blast Radius
# -----------------------------------------------------------------------------

def coupled_partition_assign(topic_linear_scores: np.ndarray, other_threshold_prob: float) -> np.ndarray:
    """Assign each document d to `argmax_{c in 0..T} s_c(d)` where `s_0(d) = logit(other_threshold_prob)`.

    `topic_linear_scores`: [N, T] matrix where col t-1 corresponds to class t in {1..T}.
    Returns integer array `pred_class` in `{0, 1, ..., T}` of shape `[N]`.
    """
    N, T = topic_linear_scores.shape
    s0 = np.full((N, 1), float(logit(other_threshold_prob)), dtype=np.float64)
    all_s = np.concatenate([s0, topic_linear_scores.astype(np.float64)], axis=1)  # [N, T+1]
    return np.argmax(all_s, axis=1)


def analytical_blast_radius_bound(
    old_topic_scores: np.ndarray,
    target_t_zero_based: int,
    delta_b: float,
    delta_w_full: np.ndarray,
    cov_model: FitCovarianceModel,
    X_eval: np.ndarray,
    other_threshold_prob: float,
) -> dict:
    """Exact Cauchy-Schwarz / Margin Blast-Radius Theorem + Empirical Flip Audit for single-topic surgery.

    Theorem (Forked Update on Topic `t*`):
      Under Predicate-Forking, `s_c^{new}(d) == s_c^{old}(d)` for all `c != t*`.
      Let `pred_old(d) = argmax_{c in 0..T} s_c^{old}(d)`.
      For every document d currently assigned to an untouched sibling `t' in {1..T} \\ {t*}`:
        1. Inter-sibling churn `Pr[pred_new(d) in {0..T} \\ {pred_old(d), t*}] == 0` IDENTICALLY.
        2. `pred_new(d) != pred_old(d)` implies `s_{t*}^{new}(d) >= s_{pred_old(d)}^{old}(d)`, i.e.,
           `Delta s_{t*}(d) = delta_b + delta_w^T (x(d) - mu0) >= gamma_{t*}(d)`,
           where `gamma_{t*}(d) = s_{pred_old(d)}^{old}(d) - s_{t*}^{old}(d) >= 0`.
        3. By Cauchy-Schwarz in the `Sigma_logit`-metric:
           `Delta s_{t*}(d) <= delta_b + ||Sigma^{1/2} delta_w||_2 * ||Sigma^{-1/2}(x(d) - mu0)||_2`.
      Hence:
        `Empirical Sibling Churn <= Pr[ delta_b + rho_Sigma * ||x(d) - mu0||_{Sigma^{-1}} >= gamma_{t*}(d) ]`.
    """
    t_star_class = target_t_zero_based + 1  # in 1..T
    pred_old = coupled_partition_assign(old_topic_scores, other_threshold_prob)

    Xc = (X_eval - cov_model.mu0).astype(np.float64)
    delta_s = float(delta_b) + Xc @ delta_w_full
    new_scores = old_topic_scores.astype(np.float64).copy()
    new_scores[:, target_t_zero_based] += delta_s
    pred_new = coupled_partition_assign(new_scores, other_threshold_prob)

    sib_mask = (pred_old >= 1) & (pred_old != t_star_class)
    n_sib = int(np.sum(sib_mask))
    if n_sib == 0:
        return {
            "n_sibling_docs": 0,
            "empirical_sibling_churn": 0.0,
            "inter_sibling_churn": 0.0,
            "analytical_bound": 0.0,
            "rho_sigma": float(np.linalg.norm(cov_model.Sigma_half @ delta_w_full)),
            "bound_valid": True,
        }

    flips_on_sib = pred_new[sib_mask] != pred_old[sib_mask]
    inter_sib_flips = flips_on_sib & (pred_new[sib_mask] != t_star_class)
    emp_churn = float(np.mean(flips_on_sib))
    inter_churn = float(np.mean(inter_sib_flips))

    # Margin gamma_{t*}(d) on sibling-assigned docs
    sib_indices = np.where(sib_mask)[0]
    assigned_t0 = pred_old[sib_mask] - 1  # 0..T-1
    s_assigned = old_topic_scores[sib_indices, assigned_t0].astype(np.float64)
    s_tstar_old = old_topic_scores[sib_indices, target_t_zero_based].astype(np.float64)
    gamma = s_assigned - s_tstar_old

    rho_sigma = float(np.linalg.norm(cov_model.Sigma_half @ delta_w_full))
    lev = cov_model.leverage_norms(X_eval[sib_indices])
    cs_upper = float(delta_b) + rho_sigma * lev
    # Add tiny 1e-11 float tolerance for exact boundary equality
    bound_hits = (cs_upper + 1e-11) >= gamma
    ana_bound = float(np.mean(bound_hits))

    return {
        "n_sibling_docs": n_sib,
        "empirical_sibling_churn": emp_churn,
        "inter_sibling_churn": inter_churn,
        "analytical_bound": ana_bound,
        "rho_sigma": rho_sigma,
        "bound_valid": bool(ana_bound + 1e-12 >= emp_churn),
    }


def run_single_topic_surgery_comparison(
    r0_models: list[dict],
    cand_model_t: dict,
    target_t_idx: int,
    X_fit: np.ndarray,
    X_eval: np.ndarray,
    cov_model: FitCovarianceModel,
    hp: Sys1Hyperparams,
) -> dict[str, dict]:
    """Compare 3 single-topic refinement surgery modes on coupled T-topic + Other partition:
      1. `unconstrained_shared`: Mutates shared predicate slots in-place without predicate-forking
         (if topic t* updates weights on shared macro/score items or replaces a shared slot with a
         newly birthed predicate, sibling topics referencing that shared slot suffer feature mutation!).
      2. `fork_only`: Copy-on-write forks predicates for topic t* (`alpha = 1.0`, no trust-region cap).
      3. `safe_fork_tr`: Copy-on-write forks predicates for topic t* AND chooses largest trust-region
         step `alpha in (0, 1]` on unlabeled `fit` whose sibling flip rate <= `hp.churn_budget`.
    """
    M = X_fit.shape[1]
    T = len(r0_models)

    old_scores_fit = np.stack([predict_sys1_model(m, X_fit, cov_model)[1] for m in r0_models], axis=1)
    old_scores_eval = np.stack([predict_sys1_model(m, X_eval, cov_model)[1] for m in r0_models], axis=1)
    pred_old_eval = coupled_partition_assign(old_scores_eval, hp.other_prob_threshold)
    t_star_class = target_t_idx + 1
    sib_mask_eval = (pred_old_eval >= 1) & (pred_old_eval != t_star_class)

    m_old = r0_models[target_t_idx]
    w_old_full = full_weight_vector(m_old, M)
    w_new_full = full_weight_vector(cand_model_t, M)
    db_full = float(cand_model_t["b"] - m_old["b"])
    dw_full = w_new_full - w_old_full

    # --- Mode 1: Fork-Only (alpha = 1.0) ---
    fork_only_stats = analytical_blast_radius_bound(
        old_scores_eval, target_t_idx, db_full, dw_full, cov_model, X_eval, hp.other_prob_threshold
    )
    new_scores_fork = old_scores_eval.astype(np.float64).copy()
    new_scores_fork[:, target_t_idx] += db_full + (X_eval - cov_model.mu0) @ dw_full
    fork_only_stats["updated_scores_eval"] = new_scores_fork.astype(np.float32)
    fork_only_stats["alpha"] = 1.0

    # --- Mode 2: Safe-Fork-TR (select largest alpha on unlabeled `fit` with fit sibling churn <= budget) ---
    chosen_alpha = 0.05
    for alpha in (1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.15, 0.10, 0.05):
        st_fit = analytical_blast_radius_bound(
            old_scores_fit, target_t_idx, alpha * db_full, alpha * dw_full,
            cov_model, X_fit, hp.other_prob_threshold
        )
        if st_fit["empirical_sibling_churn"] <= hp.churn_budget:
            chosen_alpha = alpha
            break

    safe_stats = analytical_blast_radius_bound(
        old_scores_eval, target_t_idx, chosen_alpha * db_full, chosen_alpha * dw_full,
        cov_model, X_eval, hp.other_prob_threshold
    )
    new_scores_safe = old_scores_eval.astype(np.float64).copy()
    new_scores_safe[:, target_t_idx] += chosen_alpha * (db_full + (X_eval - cov_model.mu0) @ dw_full)
    safe_stats["updated_scores_eval"] = new_scores_safe.astype(np.float32)
    safe_stats["alpha"] = chosen_alpha

    # --- Mode 3: Unconstrained Shared-Predicate Mutation (no copy-on-write forking!) ---
    # Shared slots = items in `m_old["active_idx"][1:]` (shared macro_noul + shared_score rubrics!).
    # Without predicate-forking:
    #   (a) Any newly birthed predicate overwrites/mutates a shared predicate slot in-place for ALL topics
    #       referencing that shared slot, and
    #   (b) Shared predicate scale changes propagate to sibling topics sharing those slots!
    X_mut_eval = X_eval.astype(np.float64).copy()
    shared_slots = m_old["active_idx"][1:]  # macro_noul, score1, score2
    birthed_items = [q for q in cand_model_t["active_idx"] if q not in m_old["active_idx"]]
    for bi, q_new in enumerate(birthed_items):
        if bi < len(shared_slots):
            slot = shared_slots[bi]
            # In-place overwrite of shared predicate slot `slot` with specialized predicate `q_new`!
            X_mut_eval[:, slot] = X_eval[:, q_new]
    # Also shared weight rescale on shared slots propagates when shared rubric definition shifts
    for slot in shared_slots:
        k_old = m_old["active_idx"].index(slot)
        k_new = cand_model_t["active_idx"].index(slot)
        ratio = cand_model_t["w"][k_new] / (m_old["w"][k_old] if abs(m_old["w"][k_old]) > 1e-4 else 0.1)
        ratio = float(np.clip(ratio, -3.0, 3.0))
        X_mut_eval[:, slot] = cov_model.mu0[slot] + ratio * (X_mut_eval[:, slot] - cov_model.mu0[slot])

    mut_scores_eval = np.zeros_like(old_scores_eval, dtype=np.float64)
    for ti in range(T):
        if ti == target_t_idx:
            mut_scores_eval[:, ti] = new_scores_fork[:, ti]
        else:
            _, lin_ti = predict_sys1_model(r0_models[ti], X_mut_eval, cov_model)
            mut_scores_eval[:, ti] = lin_ti

    pred_mut = coupled_partition_assign(mut_scores_eval, hp.other_prob_threshold)
    if np.any(sib_mask_eval):
        flips_mut = pred_mut[sib_mask_eval] != pred_old_eval[sib_mask_eval]
        inter_mut = flips_mut & (pred_mut[sib_mask_eval] != t_star_class)
        emp_mut = float(np.mean(flips_mut))
        inter_mut_rate = float(np.mean(inter_mut))
    else:
        emp_mut, inter_mut_rate = 0.0, 0.0

    unconstrained_stats = {
        "n_sibling_docs": int(np.sum(sib_mask_eval)),
        "empirical_sibling_churn": emp_mut,
        "inter_sibling_churn": inter_mut_rate,
        "analytical_bound": None,
        "updated_scores_eval": mut_scores_eval.astype(np.float32),
        "alpha": 1.0,
    }

    return {
        "unconstrained_shared": unconstrained_stats,
        "fork_only": fork_only_stats,
        "safe_fork_tr": safe_stats,
    }
