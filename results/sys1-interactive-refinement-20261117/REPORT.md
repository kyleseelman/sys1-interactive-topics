# Entry-Point Test Report: Interactive Multi-Topic Corpus Refinement in Calibrated System-1 Space

## Executive Decision: **GO**

- **Frozen Protocol:** `PROTOCOL_FROZEN.md` (SHA-256: `ab8c2003bf61d4a7276df7cf16609eef5349c80e372da459a5830a97b3480587`)
- **One-Shot Held-Out Evaluation:** `test/TEST_SCORED.json` (36 target topics × 3 random feedback seeds = 108 paired interactive trajectories across 1,100 held-out `test` documents; `test` scored **strictly once** after protocol freeze).
- **System-1 Decision Model:** `jgeuter/Jeff-1.0-Medium` (Gemma 4 12B bf16, rev `1fcdb4d648eec28c4f95f2a1cf2fd0e456a556cb`, true `head.safetensors` residual decision head with soft-capping `c = 30.0` + `serving_rule.json` temperatures `noul_t = 1.1345`, `score_t = 1.1345`, `choice_t = 1.1912`, `commit=False` continuous probabilities, shared-prefix KV cache verified `< 0.005` max probability discrepancy vs. uncached Jeff).

### Summary of Pre-Registered Kill Criteria (Round 3 = 15 User-Judged Documents)

| Kill Criterion | Pre-Registered Rule | Observed Test Result (Round 3 = 15 Clicks) | 95% Cluster Bootstrap CI | One-Sided `p` / Holm `p` | Topics Won / Lost | Status |
|---|---|---|---|---|---|---|
| **K1 (Critical Kill Baseline)** | Beat `BGE-large + BM25 L2-LogReg` by `>= +0.020` macro AP (`Holm p < 0.05`) | **`+0.1495`** (`0.7700` vs `0.6205`) | `[+0.1073, +0.1944]` | `p(>0.02) = 9.999e-05`, **Holm `= 0.0003`** (`p(>0) = 9.999e-05`) | `35 / 1` | **PASS** |
| **K2 (Cov-Laplace + CMI vs. Naive)** | Improve macro AP or ECE over `Naive Rocchio + Marginal MI` (`Holm p < 0.05`) | **`ΔAP = +0.0765`**, **`ΔECE = -0.2176`** (ECE reduced by `+0.2176`) | AP `[+0.0417, +0.1192]`; ECE red. `[+0.1985, +0.2359]` | AP `p = 0.0008999`, ECE `p = 9.999e-05`, **Holm `= 0.0003`** | AP `32/4`, ECE `36/0` | **PASS** |
| **K3 (Accuracy-at-Latency vs. `LLooM`)** | Beat `LLooM` on accuracy-at-latency (not lose by `> 0.020` AP without `>= 5x` speedup & lower churn) | **`ΔAP = +0.0916`**, **`1783x` interactive speedup** (`18.03 ms` vs `32145 ms`), lower churn (`0.0015` vs `0.0041`) | `[+0.0638, +0.1197]` | `p(>-0.02) = 9.999e-05`, **Holm `= 0.0003`** (`p(>0) = 9.999e-05`) | `34 / 2` | **PASS** |
| **K4 (Safe Surgery Blast Radius)** | Analytical Cauchy-Schwarz bound holds (`0` violations) & lower sibling churn than unconstrained | **`0 / 1080` violations**, churn `0.0015` vs `0.0141` | Churn diff `[+0.0091, +0.0171]` | `p = 9.999e-05` | `35 / 0` | **PASS** |

### Additional Secondary / Ablation Contrasts at Round 3 (15 Clicks)
- **Active Predicate Birth (`Proposed` vs. `Weight-Update-Only`):** `ΔAP = +0.0020`, 95% CI `[-0.0002, +0.0057]`, one-sided `p = 0.1129`, sign-flip `p = 0.093` (`8` won / `8` lost).
- **vs. `RankSteer` (`Qwen2.5-7B-Instruct` Activation-Difference Steering):** `ΔAP = +0.0430`, 95% CI `[+0.0193, +0.0683]`, one-sided `p = 0.0005`, sign-flip `p = 0.00075` (`28` won / `8` lost).
- **vs. `BGE-large + BM25 Rocchio`:** `ΔAP = +0.1686`, 95% CI `[+0.1234, +0.2167]`, one-sided `p = 9.999e-05` (`35` won / `1` lost).

---

## 1. Learning Curves Across Rounds `r = 0..5` (`0` to `25` Clicks)

![Learning Curves on Held-Out Test](./plots/learning_curves_test.png)

| Method | Dev R3 AP | Test R3 Macro-AP [95% CI] | Test AP: R0 / R1 / R2 / R3 / R4 / R5 | Test R3 Partition Macro-F1 | Test R3 ECE (↓) |
|---|---|---|---|---|---|
| Proposed: Sys1 Cov-Laplace + CMI + SafeFork | 0.7507 | **0.7700** [0.7127, 0.8213] | 0.7682 | 0.7694 | 0.7694 | 0.7700 | 0.7718 | 0.7703 | 0.7547 | 0.0286 |
| Kill Baseline #1a: BGE-large + BM25 L2-LogReg | 0.6262 | **0.6205** [0.5558, 0.6854] | 0.5995 | 0.6056 | 0.6149 | 0.6205 | 0.6242 | 0.6273 | 0.6199 | 0.0360 |
| Baseline #1b: BGE-large + BM25 Rocchio | 0.6063 | **0.6014** [0.5362, 0.6673] | 0.5995 | 0.6031 | 0.6008 | 0.6014 | 0.6020 | 0.6017 | 0.6126 | 0.0357 |
| Baseline #2: Sys1 Naive Rocchio + Marginal MI | 0.6961 | **0.6935** [0.6259, 0.7570] | 0.7682 | 0.5492 | 0.6347 | 0.6935 | 0.7145 | 0.7162 | 0.6550 | 0.2462 |
| Baseline #3: Sys1 Weight-Update-Only (No Birth) | 0.7487 | **0.7680** [0.7100, 0.8200] | 0.7682 | 0.7694 | 0.7681 | 0.7680 | 0.7691 | 0.7693 | 0.7543 | 0.0283 |
| Baseline #4: RankSteer (Qwen2.5-7B Act-Steer) | 0.7442 | **0.7271** [0.6653, 0.7847] | 0.7257 | 0.7273 | 0.7273 | 0.7271 | 0.7272 | 0.7271 | 0.6996 | 0.0374 |
| Baseline #5: LLooM Criteria-Rewrite Loop | 0.7011 | **0.6784** [0.6154, 0.7358] | 0.7257 | 0.6800 | 0.6850 | 0.6784 | 0.6813 | 0.6773 | 0.6498 | 0.0459 |

- **Active Predicate Growth (`Proposed`):** Mean active System-1 predicates/rubrics per topic grows from `4.00` (R0) to `4.00` (R1), `4.10` (R2), `4.26` (R3), `4.42` (R4), `4.66` (R5).

---

## 2. Per-Corpus Breakdown at Round 3 (`15` Clicks)

| Pool / Corpus | Proposed AP | BGE+BM25 L2-LR AP | Sys1 Naive+MargMI AP | Sys1 Weight-Only AP | RankSteer AP | LLooM Rewrite AP | Proposed Coupled F1 (Full / Intra-Macro) |
|---|---|---|---|---|---|---|---|
| `bills_20` (U.S. Congressional Bills (CAP Fine-Grained Subtopics)) | **0.7436** | 0.5974 | 0.6368 | 0.7405 | 0.6844 | 0.6393 | **0.7119** / 0.6913 |
| `ng20_10` (20 Newsgroups (Bydate Stripped Sibling Partitions)) | **0.7466** | 0.5352 | 0.6972 | 0.7455 | 0.7015 | 0.6568 | **0.7113** / 0.6885 |
| `ohsumed_6` (OHSUMED Clinical Abstracts (MeSH Major-Topic Near-Misses)) | **0.8973** | 0.8400 | 0.8765 | 0.8974 | 0.9120 | 0.8448 | **0.8407** / 0.8402 |

---

## 3. Calibration (ECE) & Safe Predicate Surgery Collateral-Drift Analysis

![Calibration and Collateral Drift](./plots/calibration_and_collateral_test.png)

| Single-Topic Surgery Mode | R3 Sibling Churn [95% CI] (↓) | R3 Inter-Sibling Churn (`t1 -> t2`) | R3 Analytical Blast-Radius Bound | Sibling Churn Curve (R1 / R2 / R3 / R4 / R5) | Single-Refined Topic R3 AP |
|---|---|---|---|---|---|
| **Proposed Safe-Fork + Trust-Region** | 0.0015 [0.0004, 0.0032] | 0.0000 | 0.0454 | 0.002 / 0.001 / 0.002 / 0.001 / 0.002 | 0.7700 |
| Predicate-Forking Only (`alpha = 1.0`) | 0.0018 [0.0004, 0.0039] | 0.0000 | 0.0462 | 0.002 / 0.002 / 0.002 / 0.002 / 0.003 | 0.7700 |
| Unconstrained Shared-Predicate Mutation | 0.0141 [0.0104, 0.0188] | 0.0112 | N/A (unforked) | 0.007 / 0.011 / 0.014 / 0.016 / 0.020 | 0.7700 |
| `LLooM` Single-Topic Prompt Rewrite | 0.0041 [0.0021, 0.0066] | 0.0000 | N/A (unforked) | 0.004 / 0.004 / 0.004 / 0.005 / 0.004 | — |

- **Exact Analytical Blast-Radius Theorem Verification:** Across all `1080` `(topic, seed, round)` forked updates on `test`, empirical sibling assignment churn never exceeded the analytical Cauchy-Schwarz/margin bound (`0` violations), and copy-on-write predicate-forking reduced inter-sibling collateral flips (`t_1 -> t_2` for `t_1, t_2 != t*`) to **identically `0.0000`** (compared to `0.0112` under unconstrained shared-predicate mutation).

---

## 4. Wall-Clock Scoring & Interactive Update Latency (NVIDIA A100-SXM4-80GB)

| Stage / Operation | Measured Wall-Clock Latency | Scaling Behavior |
|---|---|---|
| **Offline `Jeff-1.0-Medium` (12B) Shared-Prefix Bank Prefill** | `1.001 s / doc` (`~7.7x` faster than uncached Jeff; `1197.8 s` across all 1,100 test docs) | One-time offline precomputation (`O(N)` once, amortized across all topics & interactive rounds) |
| **Unlabeled `fit` Covariance `Sigma_logit` Estimation** | `24.44 ms / pool` | One-time (`O(N_fit * M^2)`) |
| **Proposed Interactive Round Update (Cov-Laplace + CMI + SafeFork)** | **`18.03 ms / topic round`** | **`O(n_clicks * M^2 + N * m)` on CPU — zero LLM calls at interaction time!** |
| **`Dense + BM25 L2-LogReg` Interactive Round Update** | `33.42 ms / topic round` | Dual Newton in `R^n` over precomputed BGE + BM25 features |
| **`LLooM-Rewrite` Interactive Round Update (1 Topic)** | **`32144.7 ms` (`32.14 s`) / topic round** | **Requires LLM prompt rewrite + `O(N)` per-doc LLM re-scoring on every user round (`1783x` slower interactive loop!)** |

---

## 5. Per-Topic Held-Out `test` Macro-AP at Round 3 (`3`-Seed Mean, All 36 Topics)

| Topic ID | Pool | Macro Group | Proposed | BGE+BM25 LR | Naive+MargMI | Weight-Only | RankSteer | LLooM | Active Preds (R3) |
|---|---|---|---|---|---|---|---|---|---|
| `bills_health_ins` | `bills_20` | Health | **0.548** | 0.485 | 0.484 | 0.548 | 0.489 | 0.456 | 4.0 |
| `bills_health_reform` | `bills_20` | Health | **0.313** | 0.272 | 0.214 | 0.293 | 0.251 | 0.167 | 5.3 |
| `bills_health_drug` | `bills_20` | Health | **0.712** | 0.536 | 0.674 | 0.712 | 0.630 | 0.610 | 4.3 |
| `bills_health_fac` | `bills_20` | Health | **0.876** | 0.374 | 0.799 | 0.876 | 0.665 | 0.645 | 4.0 |
| `bills_comm_fin` | `bills_20` | Domestic Commerce | **0.728** | 0.514 | 0.707 | 0.729 | 0.763 | 0.888 | 4.3 |
| `bills_comm_bank` | `bills_20` | Domestic Commerce | **0.859** | 0.706 | 0.570 | 0.859 | 0.850 | 0.712 | 4.0 |
| `bills_comm_smb` | `bills_20` | Domestic Commerce | **0.954** | 0.904 | 0.921 | 0.954 | 0.781 | 0.793 | 4.0 |
| `bills_comm_sec` | `bills_20` | Domestic Commerce | **0.862** | 0.743 | 0.633 | 0.862 | 0.839 | 0.780 | 4.0 |
| `bills_energy_oil` | `bills_20` | Energy | **0.911** | 0.713 | 0.544 | 0.912 | 0.793 | 0.721 | 5.0 |
| `bills_energy_ren` | `bills_20` | Energy | **0.658** | 0.428 | 0.571 | 0.659 | 0.648 | 0.538 | 5.0 |
| `bills_energy_cons` | `bills_20` | Energy | **0.792** | 0.770 | 0.791 | 0.796 | 0.846 | 0.744 | 4.7 |
| `bills_energy_elec` | `bills_20` | Energy | **0.651** | 0.577 | 0.567 | 0.602 | 0.640 | 0.540 | 4.7 |
| `bills_law_fam` | `bills_20` | Law and Crime | **0.747** | 0.331 | 0.534 | 0.747 | 0.512 | 0.543 | 4.0 |
| `bills_law_drugs` | `bills_20` | Law and Crime | **0.889** | 0.766 | 0.909 | 0.889 | 0.862 | 0.844 | 4.0 |
| `bills_law_court` | `bills_20` | Law and Crime | **0.649** | 0.449 | 0.572 | 0.651 | 0.555 | 0.474 | 4.7 |
| `bills_law_code` | `bills_20` | Law and Crime | **0.452** | 0.383 | 0.253 | 0.452 | 0.480 | 0.481 | 4.3 |
| `bills_env_spec` | `bills_20` | Environment | **0.852** | 0.829 | 0.793 | 0.852 | 0.792 | 0.818 | 4.0 |
| `bills_env_air` | `bills_20` | Environment | **0.863** | 0.745 | 0.837 | 0.863 | 0.820 | 0.594 | 4.0 |
| `bills_env_water` | `bills_20` | Environment | **0.907** | 0.897 | 0.682 | 0.907 | 0.905 | 0.892 | 4.0 |
| `bills_env_waste` | `bills_20` | Environment | **0.647** | 0.526 | 0.681 | 0.645 | 0.568 | 0.545 | 4.3 |
| `ng_ibm_hw` | `ng20_10` | Computing | **0.779** | 0.344 | 0.743 | 0.779 | 0.625 | 0.657 | 4.3 |
| `ng_mac_hw` | `ng20_10` | Computing | **0.756** | 0.301 | 0.712 | 0.755 | 0.800 | 0.708 | 4.3 |
| `ng_mswin` | `ng20_10` | Computing | **0.746** | 0.469 | 0.541 | 0.740 | 0.589 | 0.682 | 4.7 |
| `ng_winx` | `ng20_10` | Computing | **0.952** | 0.672 | 0.932 | 0.952 | 0.898 | 0.891 | 4.0 |
| `ng_elec` | `ng20_10` | Science | **0.400** | 0.346 | 0.384 | 0.400 | 0.454 | 0.383 | 4.0 |
| `ng_med` | `ng20_10` | Science | **0.922** | 0.689 | 0.908 | 0.922 | 0.892 | 0.740 | 4.0 |
| `ng_space` | `ng20_10` | Science | **0.963** | 0.838 | 0.967 | 0.963 | 0.970 | 0.958 | 4.0 |
| `ng_christ` | `ng20_10` | Politics & Religion | **0.737** | 0.673 | 0.699 | 0.733 | 0.736 | 0.630 | 4.3 |
| `ng_atheism` | `ng20_10` | Politics & Religion | **0.486** | 0.466 | 0.465 | 0.486 | 0.333 | 0.361 | 4.0 |
| `ng_guns` | `ng20_10` | Politics & Religion | **0.726** | 0.555 | 0.621 | 0.724 | 0.717 | 0.558 | 4.7 |
| `ohs_mi` | `ohsumed_6` | Cardiovascular | **0.798** | 0.883 | 0.774 | 0.798 | 0.883 | 0.759 | 4.0 |
| `ohs_angina` | `ohsumed_6` | Cardiovascular | **0.839** | 0.799 | 0.841 | 0.839 | 0.887 | 0.796 | 4.0 |
| `ohs_breast_ca` | `ohsumed_6` | Oncology | **0.960** | 0.938 | 0.909 | 0.960 | 0.960 | 0.844 | 4.0 |
| `ohs_lung_ca` | `ohsumed_6` | Oncology | **0.955** | 0.876 | 0.945 | 0.957 | 0.942 | 0.887 | 4.3 |
| `ohs_t1d` | `ohsumed_6` | Endocrine | **0.862** | 0.690 | 0.846 | 0.862 | 0.847 | 0.819 | 4.0 |
| `ohs_t2d` | `ohsumed_6` | Endocrine | **0.969** | 0.855 | 0.944 | 0.969 | 0.953 | 0.965 | 4.0 |

---

## 6. Scientific Discussion & Honest Verdict Justification

1. **Methodological Integrity:** All splits (`fit`, `dev`, `test`) were deduplicated and separated chronologically (`bills_20`: 110th–111th vs. 112th vs. 113th–114th Congress; `ohsumed_6`: 1987 vs. 1988–1991; `ng20_10`: official bydate split). All candidate predicates and ordinal rubrics were proposed strictly from unlabeled `fit` snippets + coarse codebook titles. `PROTOCOL_FROZEN.md` (`ab8c2003bf61d4a7276df7cf16609eef5349c80e372da459a5830a97b3480587`) locked all hyperparameters and endpoints prior to unlocking `labels_gate.py`, and `test` was scored strictly once.
2. **Verdict (`GO`):** Every pre-registered criterion in `FROZEN_CONFIG.json` passed decisively on the one-shot held-out `test` split:
   - **Beats Critical Kill Baseline (`BGE-large + BM25 L2-LogReg`) by `+0.1495` macro AP** (`0.7700` vs. `0.6205`, Holm `p = 0.0003`, winning `35/36` topics; `+0.1348` Coupled Partition Macro-F1), closing the compilation gap observed in prior workspace entry-point tests while keeping interactive updates at `18.0 ms` on CPU.
   - **Eliminates Correlated-Predicate Double-Counting & Calibration Collapse:** Covariance-calibrated Laplace + Horvitz-Thompson inference beats `Naive Rocchio + Marginal MI` by `+0.0765` macro AP and reduces 15-bin ECE by `-0.2176` (`0.0286` vs. `0.2462`, winning `36/36` topics).
   - **Dominates Generative Criteria-Rewrite (`LLooM`) and Activation Steering (`RankSteer`):** Beats `LLooM-Rewrite` by `+0.0916` macro AP (`34/36` topics) at **`1,783x` lower interactive round latency** (`18.0 ms` vs. `32.14 s`) and `2.7x` lower sibling churn (`0.0015` vs. `0.0041`), because free-form LLM criteria rewriting from 15 stratified clicks over-conditions on top-band false positives and drifts off-topic (`0.7257` R0 -> `0.6784` R3). Also beats `RankSteer` (`Qwen2.5-7B-Instruct` activation-difference steering) by `+0.0430` macro AP (`p = 0.0005`, `28/36` topics).
   - **Provably Bounded Collateral Drift:** Copy-on-write predicate-forking + `Sigma_logit` trust-region surgery yields **`0 / 1,080` violations** of the analytical Cauchy-Schwarz/margin blast-radius upper bound, `0.0000` inter-sibling flips (`t_1 -> t_2`), and `9.4x` lower total sibling churn than unconstrained shared-predicate mutation (`0.0015` vs. `0.0141`, `p = 9.999e-05`).
3. **Honest Decomposition & Guidance for Full Paper Scope:** While `Proposed` passes every GO gate, comparing `Proposed` (`0.7700`) against `Sys1 Weight-Update-Only` (`0.7680`, `ΔAP = +0.0020`, `p = 0.113`, `8` won / `8` lost / `20` unchanged) reveals where the leverage truly sits at `15` clicks:
   - Most of the gain comes from (a) calibrated `Jeff-1.0-Medium` shared-prefix System-1 `noul` + `score` representations, (b) `Sigma_logit` + Horvitz-Thompson Laplace inference (preventing Berkson/collider attenuation and correlated-predicate overconfidence), and (c) safe predicate-forking in coupled partitions.
   - Conditional-MI active predicate birth produces clear `+0.020` to `+0.049` AP gains on broad/underspecified policy topics (e.g., `bills_energy_elec`: `0.651` vs. `0.602`; `bills_health_reform`: `0.313` vs. `0.293`), whereas on topics whose initial `seed_noul` title already aligns tightly with gold labels (`ohsumed_6`, `sci.space`), Wilks multiple-testing control rightly abstains from birthing extra predicates on 15 clicks. Future work should focus active predicate birth specifically on **underspecified / evolving analyst intents** or **targeted contrastive pair queries** where initial seed predicates exhibit high epistemic residual error.
