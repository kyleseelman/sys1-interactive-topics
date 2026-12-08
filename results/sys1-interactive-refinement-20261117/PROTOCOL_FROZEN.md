# PROTOCOL_FROZEN — Interactive Multi-Topic Corpus Refinement in Calibrated System-1 Space

- **Frozen timestamp (UTC):** `2026-11-18T06:41:50+00:00`
- **System-1 decision model:** `jgeuter/Jeff-1.0-Medium` (Gemma 4 12B bf16, rev `1fcdb4d648eec28c4f95f2a1cf2fd0e456a556cb`, `head.safetensors` + `serving_rule.json`, `commit=False` calibrated probabilities, shared-prefix KV cache verified `< 1e-2` vs uncached).
- **Predicate/Rubric Proposer (fit-only, zero labels):** `Qwen/Qwen2.5-14B-Instruct` (`cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`).
- **Static Dense + BM25 Kill Baseline:** `BAAI/bge-large-en-v1.5` (`d4aa6901d3a41ba39fb536a557fa166f842b0e09`, 1024-d) + fit-only Okapi BM25 (`k1=1.5, b=0.75`) prior-anchored L2-Logistic & Rocchio probes.
- **LLM Reranker / Rewrite Baselines:** `Qwen/Qwen2.5-7B-Instruct` (`RankSteer` activation-difference steering & `LLooM`-style generative criteria-rewrite loop).
- **Dev iterations used:** `1 (documented in ITERATION.md)`.
- **Leakage lock:** Held-out `test` labels are cryptographically gated by `labels_gate.py` until this file and `PROTOCOL_FROZEN.sha256` exist, and `score_test_once.py` refuses re-execution once `test/TEST_SCORED.json` is written.

## 1. Corpora, Zero-Leakage Splits, and 36 Target Topics
- `bills_20` (U.S. Congressional Bills, `zli12321/Bills`): 20 fine-grained CAP subtopics in 5 coupled macro-groups (`Health`, `Domestic Commerce`, `Energy`, `Law and Crime`, `Environment`) + `Other` slack. Chronological split: `fit` = 110th–111th Congress (520 docs), `dev` = 112th Congress (300 docs), `test` = 113th–114th Congress (520 docs).
- `ng20_10` (20 Newsgroups, stripped headers/footers/quotes): 10 near-miss sibling groups in 3 clusters (`Computing`, `Science`, `Politics & Religion`) + `Other` slack (`fit` = 320, `dev` = 200, `test` = 340 from held-out bydate split).
- `ohsumed_6` (OHSUMED MEDLINE clinical abstracts): 6 clinical MeSH major-topic sibling descriptors in 3 pairs (`Cardiovascular`, `Oncology`, `Endocrine`) + `Other` clinical near-misses (`fit` = 220 [1987], `dev` = 150 [1987 disjoint], `test` = 240 [1988–1991]).

| Topic ID | Pool | Macro Group | Title | Zero-Shot Seed Description |
|---|---|---|---|---|
| `bills_health_ins` | `bills_20` | Health | Health Insurance | Legislation concerning health insurance coverage and benefits. |
| `bills_health_reform` | `bills_20` | Health | Health Care Reform | Legislation concerning systemic health care delivery and payment reform. |
| `bills_health_drug` | `bills_20` | Health | Pharmaceutical & Drug Industry | Legislation concerning prescription drugs and pharmaceutical regulation. |
| `bills_health_fac` | `bills_20` | Health | Medical Facilities | Legislation concerning hospitals, clinics, and medical facilities. |
| `bills_comm_fin` | `bills_20` | Domestic Commerce | Consumer Finance | Legislation concerning consumer credit, mortgages, and financial protection. |
| `bills_comm_bank` | `bills_20` | Domestic Commerce | Banking Institutions | Legislation concerning banks, depository institutions, and banking oversight. |
| `bills_comm_smb` | `bills_20` | Domestic Commerce | Small Businesses | Legislation concerning small business loans, programs, and assistance. |
| `bills_comm_sec` | `bills_20` | Domestic Commerce | Securities & Commodities | Legislation concerning securities markets, exchanges, and commodities. |
| `bills_energy_oil` | `bills_20` | Energy | Natural Gas & Oil | Legislation concerning petroleum, oil drilling, and natural gas production. |
| `bills_energy_ren` | `bills_20` | Energy | Alternative & Renewable Energy | Legislation concerning solar, wind, biofuels, and renewable energy. |
| `bills_energy_cons` | `bills_20` | Energy | Energy Conservation | Legislation concerning energy efficiency and conservation standards. |
| `bills_energy_elec` | `bills_20` | Energy | Electric Power & Grid | Legislation concerning electric utilities, power generation, and transmission. |
| `bills_law_fam` | `bills_20` | Law and Crime | Domestic & Family Law | Legislation concerning family law, domestic relations, and juvenile matters. |
| `bills_law_drugs` | `bills_20` | Law and Crime | Controlled Substances & Illegal Drugs | Legislation concerning illicit drug trafficking and enforcement. |
| `bills_law_court` | `bills_20` | Law and Crime | Courts & Judicial Administration | Legislation concerning federal courts, judgeships, and judicial procedure. |
| `bills_law_code` | `bills_20` | Law and Crime | Criminal & Civil Code | Legislation amending criminal offenses, sentencing, and civil liability. |
| `bills_env_spec` | `bills_20` | Environment | Species & Forest Protection | Legislation concerning wildlife conservation, endangered species, and forests. |
| `bills_env_air` | `bills_20` | Environment | Air Quality & Emissions | Legislation concerning air pollution, emissions, and clean air regulation. |
| `bills_env_water` | `bills_20` | Environment | Safe Drinking Water | Legislation concerning drinking water quality and municipal water safety. |
| `bills_env_waste` | `bills_20` | Environment | Hazardous Waste & Toxics | Legislation concerning toxic substances, Superfund, and hazardous waste. |
| `ng_ibm_hw` | `ng20_10` | Computing | IBM PC Hardware | Discussions about IBM PC compatible computer hardware and components. |
| `ng_mac_hw` | `ng20_10` | Computing | Apple Macintosh Hardware | Discussions about Apple Macintosh computer hardware and peripherals. |
| `ng_mswin` | `ng20_10` | Computing | Microsoft Windows OS | Discussions about the Microsoft Windows operating system and software. |
| `ng_winx` | `ng20_10` | Computing | X Window System | Discussions about the X11 Window System on Unix workstations. |
| `ng_elec` | `ng20_10` | Science | Electronics & Circuits | Discussions about electronic circuits, components, and electrical engineering. |
| `ng_med` | `ng20_10` | Science | Medicine & Health Science | Discussions about medical conditions, clinical treatments, and health. |
| `ng_space` | `ng20_10` | Science | Space & Astronautics | Discussions about space exploration, spacecraft, and astronomy. |
| `ng_christ` | `ng20_10` | Politics & Religion | Christianity | Discussions about Christian faith, theology, and church doctrine. |
| `ng_atheism` | `ng20_10` | Politics & Religion | Atheism & Secularism | Discussions about atheism, skepticism, and secular philosophy. |
| `ng_guns` | `ng20_10` | Politics & Religion | Firearms Policy & Politics | Discussions about gun laws, firearms regulation, and Second Amendment politics. |
| `ohs_mi` | `ohsumed_6` | Cardiovascular | Myocardial Infarction | Clinical studies primarily focused on acute myocardial infarction. |
| `ohs_angina` | `ohsumed_6` | Cardiovascular | Angina Pectoris | Clinical studies primarily focused on angina pectoris chest pain syndromes. |
| `ohs_breast_ca` | `ohsumed_6` | Oncology | Breast Neoplasms | Clinical studies primarily focused on breast cancer diagnosis and therapy. |
| `ohs_lung_ca` | `ohsumed_6` | Oncology | Lung Neoplasms | Clinical studies primarily focused on lung and bronchial carcinoma. |
| `ohs_t1d` | `ohsumed_6` | Endocrine | Insulin-Dependent Diabetes | Clinical studies primarily focused on insulin-dependent diabetes mellitus. |
| `ohs_t2d` | `ohsumed_6` | Endocrine | Non-Insulin-Dependent Diabetes | Clinical studies primarily focused on non-insulin-dependent diabetes mellitus. |

## 2. Frozen Hyperparameters (Selected on `dev` Only)
```json
{
  "sys1_hp": {
    "cov_shrinkage": 0.15,
    "cov_ridge": 0.05,
    "reg_lambda": 3.0,
    "birth_reg_mult": 2.0,
    "ht_likelihood_eta": 0.75,
    "bias_reg": 0.25,
    "prior_pseudo_count": 6.0,
    "residual_trigger_max_err": 0.3,
    "min_residual_errors": 2,
    "wilks_scale": 0.35,
    "cmi_min_gain": 0.01,
    "max_births_per_round": 1,
    "max_active_predicates": 8,
    "other_prob_threshold": 0.15,
    "churn_budget": 0.025,
    "rocchio_beta": 0.35
  },
  "dense_hp": {
    "hyb_dense_weight": 0.65,
    "lex_scale": 1.0,
    "query_feat_scale": 0.6,
    "l2_reg": 0.25,
    "ht_likelihood_eta": 0.75,
    "bias_reg": 0.25,
    "prior_pseudo_count": 6.0,
    "rocchio_pos": 0.6,
    "rocchio_neg": 0.25
  },
  "ranksteer_hp": {
    "steer_alpha": 8.0,
    "prior_pseudo_count": 6.0
  },
  "primary_round": 3,
  "clicks_per_round": 5,
  "seeds": [
    0,
    1,
    2
  ],
  "bootstrap_B": 10000,
  "kill_criteria": {
    "K1_min_ap_gain_vs_dense_bm25_l2logreg": 0.02,
    "K1_alpha": 0.05,
    "K2_improve_ap_or_ece_vs_naive_rocchio_marg_mi": true,
    "K3_max_ap_loss_vs_lloom_without_5x_speed_and_lower_churn": -0.02
  }
}
```

## 3. Pre-Registered Primary Endpoints & Explicit GO / NO-GO Kill Criteria (Round 3 = 15 Clicks)
Inference: Paired across all **36 target topics × 3 feedback seeds** (`B = 10,000` two-stage cluster bootstrap resampling topics then seeds within topic, centered one-sided p-values, Holm-Bonferroni correction across the primary family at `alpha = 0.05`).

1. **Kill Criterion 1 (vs. Static Dense + BM25 L2-Logistic Probe):**
   - **NO-GO** if at Round 3 (`15` labeled docs) `proposed_sys1_cov_cmi` fails to beat `dense_bm25_l2logreg` by `>= +0.020` macro AP (`H0: Delta_AP <= +0.020`, Holm-adjusted `p < 0.05` required to pass).
2. **Kill Criterion 2 (Covariance Calibration + Conditional MI vs. Naive Rocchio + Marginal MI):**
   - **NO-GO** if `proposed_sys1_cov_cmi` fails to improve either macro AP OR probability ECE over `sys1_naive_rocchio_marg_mi` at Round 3 (`Holm-adjusted p < 0.05`).
3. **Kill Criterion 3 (Accuracy-at-Latency & Churn vs. `LLooM`-Style Generative Rewrite Loop):**
   - **NO-GO** if `proposed_sys1_cov_cmi` loses to `lloom_rewrite` by `> 0.020` macro AP without achieving `>= 5x` interactive update speedup AND lower sibling collateral churn (or fails non-inferiority `H0: Delta_AP <= -0.020` at Holm-adjusted `p < 0.05` when speedup/churn criteria are not met).
4. **Safe Surgery Blast-Radius Soundness:**
   - Analytical Cauchy-Schwarz/margin blast-radius upper bound must hold empirically (`0` bound violations) with strictly lower sibling collateral churn under `safe_fork_tr` than `unconstrained_shared`.

**Verdict Rule:** **GO** if and only if ALL criteria above pass on the one-shot held-out `test` evaluation; otherwise **NO-GO**.

## 4. Artifact & Source Code SHA-256 Manifest
### Stage & Config Artifacts
```json
{
  "FROZEN_CONFIG.json": "8de215c925e76c672ce903957a4dd0e552baa0c0a6d4e9975004c97ded95e8db",
  "data/manifest.json": "4ba296d5875cd190a1e389743373e06fcf2efc8ac9a836587fd0630aaccf6790",
  "dev/dev_results.json": "ab6919c647ed28664311cfb9582147cfc2c066561fb0a52e6de9bc016310b9f2",
  "stage/feedback_clicks.json": "c45a5772342cbbe0cd158068168bdaf0750188b6688da54647983cbf2f567d4e",
  "stage/lloom_rewrites.json": "f84715d6f7cd376f535b90c64774204f92c7f51202173ba0b0478e3e7c10eb9f",
  "stage/predicate_banks.json": "cf34ac90702d5b6048c2ac6f08026b7caae4c67841ae8faf167ab4d6b1ba5200"
}
```

### Source Code
```json
{
  "__init__.py": "214f15453f9c908d2f258bd4c7d79a5b50d4fc1fb8814eff90080b0330bd98b2",
  "dense_bm25_baselines.py": "4b77d998f32f55f3d92bde9317dd552ab94482a2c03d9bb21623a904b8e1f89a",
  "embed_bm25.py": "f5f7737702207982dbd2a5105b3303cff349e53637ed16952d76192edb4453cc",
  "evaluator.py": "11b29032737d3a12a027a24bb361e2f2249f3eb40c633d5376a6d72f31363d06",
  "feedback_clicks.py": "d0417eb8df99206aa5c647bfb8b15033234848e8bd500ea0824fd987ca45213a",
  "freeze_protocol.py": "f2dbf08e13ee96bb92097a958351b0ddd144c91cfeeaedef76e27c2db34e83fd",
  "generate_report.py": "be8e298a913c1fa2feb20ba5c99c4cbc2ee0a33868c511a0bce2f7c9593e47b8",
  "jeff_engine.py": "71c773460a42dbd21bc1e6b2cd1a5b4cb13b991e5aad98e6f5c03fba33966a5d",
  "labels_gate.py": "fba8cde85ba0d64e7dd51e763438e57b490a9311baf43c48c5480be681f0cb43",
  "llm_baselines.py": "20036317b4dfe9d5e3438f0dd800834a7f90778d3facc814cea4ba62ae216b90",
  "metrics_stats.py": "48f6c484e181c3a1c58e3f5451fe911bf0070c92ad0e333b7c24758af35f4857",
  "paths.py": "d82a0c09763dbd7206f8dcb14275273fe713c41652ed9d8d7aaa27de2047543b",
  "prepare_data.py": "b66cc5bec14f4e6b8c43dc760f803395300ae7940d510ee9f140d6f57975790e",
  "propose_predicates.py": "9f1c77ca9ac5e45d3bacad6568c9759dae07991e8799f978ba7cf4d7b15ca2d4",
  "run_dev.py": "16b91b7737b5f60c65826d5de862c3a87533ed2ec2fb40b883e96075476cda5b",
  "run_jeff_shards.py": "662ad8afa28bb0e8072267dff9578986510d6403a046d1f10be3f94a1c02f499",
  "score_test_once.py": "eb461ca4882abe1ee60e3292ba0d3d9a545a6567ddfd01821c8d44db289532f6",
  "sys1_method.py": "5701ca1d3453384b412a79f260562e0ee0549e2681cf0bc7dd83b46d4fd0f5c6",
  "tasks.py": "aff014020df28b95bd8f9cb225024bd677ff956835e6819734ef32b71b2b40d4",
  "tests/test_blast_radius.py": "9cce0c29379d42b0eeeae28ed433ad353df08ab220fa46b4061025d43905018e",
  "tests/test_covariance_cmi.py": "97124228b490e8989eca27bf8b88732798cf814c20d0424305fd0edd1f645830",
  "tests/test_jeff_parity.py": "bdb81201402a3e9b58522ed13573b0be83d6aa0358a382fab424cba1a54862ee",
  "tests/test_prefix_kv_cache.py": "d905ae1f095899973c775f64e6aaa3c680a35ce1cdd4015d7850c23c212495d2",
  "tests/test_zero_leakage.py": "7deec527399d896e05fd89b2f480a261c21208708968df826f99a740e1b70c59"
}
```
