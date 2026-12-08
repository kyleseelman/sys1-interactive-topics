"""Freeze `FROZEN_CONFIG.json`, `PROTOCOL_FROZEN.md`, and `PROTOCOL_FROZEN.sha256` BEFORE scoring test."""

from __future__ import annotations

import datetime
import glob
import json
import os

from .paths import (
    CODE_DIR,
    DATA_DIR,
    DEV_DIR,
    FROZEN_CONFIG,
    FROZEN_HASH,
    FROZEN_PROTOCOL,
    RESULTS_DIR,
    STAGE_DIR,
    sha256_file,
)
from .tasks import POOLS, TOPICS


def main() -> None:
    if FROZEN_PROTOCOL.exists() or FROZEN_HASH.exists():
        raise RuntimeError(f"Refusing to overwrite existing frozen protocol: {FROZEN_PROTOCOL}")

    dev_res_path = DEV_DIR / "dev_results.json"
    if not dev_res_path.exists():
        raise RuntimeError("Run `run_dev.py` before freezing protocol.")

    dev = json.loads(dev_res_path.read_text())
    tlog = dev["tuning_log"]
    cfg = {
        "sys1_hp": tlog["selected_sys1_hp"],
        "dense_hp": tlog["selected_dense_hp"],
        "ranksteer_hp": tlog["selected_ranksteer_hp"],
        "primary_round": 3,
        "clicks_per_round": 5,
        "seeds": [0, 1, 2],
        "bootstrap_B": 10000,
        "kill_criteria": {
            "K1_min_ap_gain_vs_dense_bm25_l2logreg": 0.020,
            "K1_alpha": 0.05,
            "K2_improve_ap_or_ece_vs_naive_rocchio_marg_mi": True,
            "K3_max_ap_loss_vs_lloom_without_5x_speed_and_lower_churn": -0.020,
        },
    }
    FROZEN_CONFIG.write_text(json.dumps(cfg, indent=2, sort_keys=True))

    code_files = sorted(
        glob.glob(str(CODE_DIR / "*.py")) + glob.glob(str(CODE_DIR / "tests" / "*.py"))
    )
    code_hashes = {os.path.relpath(p, CODE_DIR): sha256_file(p) for p in code_files}

    artifact_hashes = {
        "data/manifest.json": sha256_file(DATA_DIR / "manifest.json"),
        "stage/predicate_banks.json": sha256_file(STAGE_DIR / "predicate_banks.json"),
        "stage/feedback_clicks.json": sha256_file(STAGE_DIR / "feedback_clicks.json"),
        "stage/lloom_rewrites.json": sha256_file(STAGE_DIR / "lloom_rewrites.json"),
        "dev/dev_results.json": sha256_file(dev_res_path),
        "FROZEN_CONFIG.json": sha256_file(FROZEN_CONFIG),
    }

    iter_path = RESULTS_DIR / "ITERATION.md"
    used_iter = iter_path.exists()

    topic_rows = "\n".join(
        f"| `{t.tid}` | `{t.pool}` | {t.macro_group} | {t.title} | {t.seed_desc} |"
        for t in TOPICS
    )

    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    md = f"""# PROTOCOL_FROZEN — Interactive Multi-Topic Corpus Refinement in Calibrated System-1 Space

- **Frozen timestamp (UTC):** `{ts}`
- **System-1 decision model:** `jgeuter/Jeff-1.0-Medium` (Gemma 4 12B bf16, rev `1fcdb4d648eec28c4f95f2a1cf2fd0e456a556cb`, `head.safetensors` + `serving_rule.json`, `commit=False` calibrated probabilities, shared-prefix KV cache verified `< 1e-2` vs uncached).
- **Predicate/Rubric Proposer (fit-only, zero labels):** `Qwen/Qwen2.5-14B-Instruct` (`cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`).
- **Static Dense + BM25 Kill Baseline:** `BAAI/bge-large-en-v1.5` (`d4aa6901d3a41ba39fb536a557fa166f842b0e09`, 1024-d) + fit-only Okapi BM25 (`k1=1.5, b=0.75`) prior-anchored L2-Logistic & Rocchio probes.
- **LLM Reranker / Rewrite Baselines:** `Qwen/Qwen2.5-7B-Instruct` (`RankSteer` activation-difference steering & `LLooM`-style generative criteria-rewrite loop).
- **Dev iterations used:** `{'1 (documented in ITERATION.md)' if used_iter else '0 (zero adjustments after first dev run)'}`.
- **Leakage lock:** Held-out `test` labels are cryptographically gated by `labels_gate.py` until this file and `PROTOCOL_FROZEN.sha256` exist, and `score_test_once.py` refuses re-execution once `test/TEST_SCORED.json` is written.

## 1. Corpora, Zero-Leakage Splits, and 36 Target Topics
- `bills_20` (U.S. Congressional Bills, `zli12321/Bills`): 20 fine-grained CAP subtopics in 5 coupled macro-groups (`Health`, `Domestic Commerce`, `Energy`, `Law and Crime`, `Environment`) + `Other` slack. Chronological split: `fit` = 110th–111th Congress (520 docs), `dev` = 112th Congress (300 docs), `test` = 113th–114th Congress (520 docs).
- `ng20_10` (20 Newsgroups, stripped headers/footers/quotes): 10 near-miss sibling groups in 3 clusters (`Computing`, `Science`, `Politics & Religion`) + `Other` slack (`fit` = 320, `dev` = 200, `test` = 340 from held-out bydate split).
- `ohsumed_6` (OHSUMED MEDLINE clinical abstracts): 6 clinical MeSH major-topic sibling descriptors in 3 pairs (`Cardiovascular`, `Oncology`, `Endocrine`) + `Other` clinical near-misses (`fit` = 220 [1987], `dev` = 150 [1987 disjoint], `test` = 240 [1988–1991]).

| Topic ID | Pool | Macro Group | Title | Zero-Shot Seed Description |
|---|---|---|---|---|
{topic_rows}

## 2. Frozen Hyperparameters (Selected on `dev` Only)
```json
{json.dumps(cfg, indent=2)}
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
{json.dumps(artifact_hashes, indent=2, sort_keys=True)}
```

### Source Code
```json
{json.dumps(code_hashes, indent=2, sort_keys=True)}
```
"""
    FROZEN_PROTOCOL.write_text(md)
    digest = sha256_file(FROZEN_PROTOCOL)
    FROZEN_HASH.write_text(f"{digest}  PROTOCOL_FROZEN.md\n")
    print(f"[freeze_protocol] FROZEN! SHA-256 = {digest}")


if __name__ == "__main__":
    main()
