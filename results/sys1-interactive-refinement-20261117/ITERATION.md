# Documented Dev-Only Iteration (Iteration 1 of Max 1 Allowed)

## 1. Observation on Initial Dev Pilot (`dev` split ONLY; `test` locked and uncomputed)
In the initial `dev` pilot run across the 36 topics (`bills_20`, `ng20_10`, `ohsumed_6`):
- All four primary contrasts already passed on `dev` (`Proposed` beat `Dense+BM25 L2-LogReg` by `+0.1222` macro AP, beat `Naive Rocchio + Marginal MI` by `+0.0607` AP and `-0.2043` ECE, beat `LLooM-Rewrite` by `+0.0435` AP, and reduced sibling collateral churn by `-0.0300` with `0` blast-radius bound violations).
- However, inspecting the round-by-round `dev` learning curve showed two principled small-sample artifacts:
  1. **Berkson / Collider Selection Attenuation (`w_seed` shrinking from `0.80` to `0.60`):** Because 4 of every 5 feedback clicks per round come from the top-75 candidate stratum (where `seed_noul` is high on *both* true positives and hard near-miss negatives, while only 1 click/round samples the low-scoring background stratum), an unweighted log-likelihood attenuated the primary retrieval coordinate `w_seed` (`R0 AP = 0.7479 -> R3 AP = 0.7447`).
  2. **Multiple-Testing False Predicate Births at Low Positive Counts:** Searching ~17 candidate predicates with a flat `0.010` NLL threshold when `< 2` positive clicks had been observed allowed spurious candidate births on noisy 5-click draws (`Proposed 0.7447` vs `Weight-Only 0.7458`).

## 2. Principled Domain-General Fix Applied Symmetrically Before Freezing
1. **Tempered Horvitz-Thompson Stratum Likelihood Weighting (`ht_likelihood_eta`):** Weighted clicked observations in the Newton-IRLS log-likelihood by known UI stratum sampling inverse-propensities `(S_g / n_g)^eta` (normalized to sum to `n`), applied **symmetrically** to both `Proposed` / `Weight-Only` AND the critical kill baseline `Dense+BM25-L2LogReg` (which tunes `ht_likelihood_eta in {0.0, 0.75}` on `dev`).
2. **Wilks Multiple-Testing Support Gate for CMI Birth:** Required minimum class support (`>= 2` positives, `>= 4` negatives, `>= 2` high-residual feedback docs) and scaled the minimum ALO-CMI threshold as `wilks_scale * ln(|C_t|) / (2 n)` with `birth_reg_mult = 2.0` on newly born predicates.

No further dev iterations were performed; `PROTOCOL_FROZEN.md` and `PROTOCOL_FROZEN.sha256` were immediately frozen after re-running `run_dev.py`.
