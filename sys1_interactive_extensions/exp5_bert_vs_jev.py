"""Experiment 5: Testing Jordan's Hypothesis ("Jev is a fancier version of BERT").

Evaluates calibrated encoder NLI cross-encoders (`ModernBERT-large-zeroshot-v2.0` [0.40B] and
`DeBERTa-v3-large-mnli-fever-anli-ling-wanli` [0.44B]) as drop-in replacements for `Jeff-12B` / `Jeff-4B`
inside our exact frozen Calibrated Predicate-Space Interactive Refinement (`SafeFork`) pipeline across ALL 36 topics
(`bills_20`, `ohsumed_6`, `ng20_10`; 108 trajectories) and the 16-topic 4-model ladder (`0.4B -> 4B -> 12B`).

Zero test-label leakage:
  - Raw NLI log-odds are computed on `fit`, `dev`, and `test` texts.
  - A 2-parameter Platt/temperature map `(T, bias)` per NLI backbone is fit strictly on `dev` seed predicates
    against `dev` labels (`load_non_test_labels(..., "dev")`).
  - Interactive clicks, hyperparameters (`FROZEN_CONFIG`), and evaluation metrics are 100% identical to the frozen protocol.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import re
import sys
import time
import numpy as np
from scipy.optimize import minimize

WORKSPACE = Path("/home/builder/workspace")
if str(WORKSPACE / "entry_points") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "entry_points"))

from sys1_interactive_refinement import labels_gate
from sys1_interactive_refinement.dense_bm25_baselines import (
    DenseBM25Hyperparams,
    fit_predict_dense_bm25_l2logreg,
)
from sys1_interactive_refinement.jeff_engine import (
    calibrated_log_odds_from_item_probs,
    load_jeff_cache,
)
from sys1_interactive_refinement.metrics_stats import (
    cluster_bootstrap_mean,
    compute_ap,
    compute_ece,
    compute_partition_f1,
    paired_cluster_test_greater,
)
from sys1_interactive_refinement.paths import CACHE_DIR, FROZEN_CONFIG, STAGE_DIR, gpu_lock, hf_lock
from sys1_interactive_refinement.prepare_data import load_docs, load_non_test_labels
from sys1_interactive_refinement.sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    coupled_partition_assign,
    fit_cov_laplace_active,
    fit_naive_rocchio_marg_mi_round,
    predict_sys1_model,
    run_single_topic_surgery_comparison,
    select_births_cmi,
)
from sys1_interactive_refinement.tasks import topics_for_pool

OUT_DIR = WORKSPACE / "entry_points" / "results" / "sys1-interactive-extensions-20261119"
EXT5_CACHE = OUT_DIR / "cache_exp5_bert"

NLI_MODELS = {
    "modernbert_large": {
        "repo": "MoritzLaurer/ModernBERT-large-zeroshot-v2.0",
        "params_b": 0.395,
        "max_length": 1024,
        "batch_size": 256,
    },
    "deberta_v3_large": {
        "repo": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "params_b": 0.435,
        "max_length": 512,
        "batch_size": 192,
    },
}


def _inflect_3sg(v: str) -> str:
    if v.endswith("y") and len(v) > 1 and v[-2] not in "aeiou":
        return v[:-1] + "ies"
    if v.endswith(("s", "sh", "ch", "x", "z", "o")):
        return v + "es"
    if v == "have":
        return "has"
    return v + "s"


def item_to_declarative_hypotheses(it: dict) -> list[str]:
    """Deterministically convert a predicate-bank question into natural declarative NLI hypothesis sentence(s)."""
    instr = it["instructions"].strip()
    if it["qtype"] == "noul":
        s = instr.rstrip("?")
        subj_pat = (
            r"(?:this document|the bill|the snippet|the document|the passage|"
            r"the study|the post|the article|the legislation|the text)"
        )
        m = re.match(
            rf"^Does ({subj_pat}) (primarily |specifically |explicitly |directly |mainly )?([a-z]+)\b(.*)$",
            s,
        )
        if m:
            subj = m.group(1)[0].upper() + m.group(1)[1:]
            adv = m.group(2) or ""
            verb = _inflect_3sg(m.group(3))
            return [f"{subj} {adv}{verb}{m.group(4)}."]

        focus_pat = (
            rf"(?:{subj_pat}|(?:the (?:main|primary) (?:focus|topic|subject) of {subj_pat}))"
        )
        m = re.match(rf"^Is ({focus_pat}) (.*)$", s)
        if m:
            subj = m.group(1)[0].upper() + m.group(1)[1:]
            return [f"{subj} is {m.group(2)}."]

        return [f"{instr} {it['criteria']['true']}"]

    m_sc = re.match(r"^How central is (.*) to this document\?$", instr)
    if m_sc:
        topic_phrase = m_sc.group(1).strip()
        cap_phrase = topic_phrase[0].upper() + topic_phrase[1:]
        return [
            f"{cap_phrase} is unrelated or absent from this document.",
            f"{cap_phrase} receives only a brief or tangential mention in this document.",
            f"{cap_phrase} is a substantial secondary component of this document.",
            f"{cap_phrase} is the central primary focus of this document.",
        ]
    return [f"{instr} {lv}." for lv in it["criteria"]]


def score_pool_split_nli_raw(
    model_key: str,
    model_cfg: dict,
    pid: str,
    split: str,
    items: list[dict],
    texts: list[str],
) -> dict[str, np.ndarray]:
    """Score all `N x M` (doc, item) pairs with an encoder NLI cross-encoder and cache raw logits."""
    out_npz = EXT5_CACHE / f"{model_key}_{pid}_{split}_raw.npz"
    if out_npz.exists():
        d = np.load(out_npz)
        return {k: d[k] for k in d.files}

    # Build flat list of hypotheses per item
    flat_hyps: list[str] = []
    item_slices: list[tuple[int, int, str]] = []
    for it in items:
        hyps = item_to_declarative_hypotheses(it)
        s0 = len(flat_hyps)
        flat_hyps.extend(hyps)
        item_slices.append((s0, len(flat_hyps), it["qtype"]))

    H = len(flat_hyps)
    N = len(texts)
    trunc_texts = [tx[:3600] if len(tx) > 3600 else tx for tx in texts]

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    with hf_lock():
        folder = snapshot_download(model_cfg["repo"])

    raw_binary_z = np.zeros((N, len(items)), dtype=np.float32)
    raw_score_z = np.zeros((N, len(items), 4), dtype=np.float32)

    with gpu_lock():
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        mod = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, dtype=torch.bfloat16
        ).cuda().eval()

        # Identify entailment vs contradiction/not_entailment indices from config
        l2i = {k.lower(): int(v) for k, v in mod.config.label2id.items()}
        ent_idx = l2i["entailment"]
        neg_idx = l2i.get("contradiction", l2i.get("not_entailment", 1))

        # Warmup 1 doc
        w_prem = [trunc_texts[0]] * H
        w_enc = tok(
            w_prem, flat_hyps, padding=True, truncation=True, max_length=model_cfg["max_length"], return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            _ = mod(**w_enc)
        torch.cuda.synchronize()

        bs = model_cfg["batch_size"]
        all_pair_prems = [tx for tx in trunc_texts for _ in range(H)]
        all_pair_hyps = flat_hyps * N
        total_pairs = len(all_pair_prems)
        flat_ent_minus_neg = np.zeros(total_pairs, dtype=np.float32)
        flat_ent_only = np.zeros(total_pairs, dtype=np.float32)

        t0 = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, total_pairs, bs):
                end = min(total_pairs, start + bs)
                enc = tok(
                    all_pair_prems[start:end],
                    all_pair_hyps[start:end],
                    padding=True,
                    truncation=True,
                    max_length=model_cfg["max_length"],
                    return_tensors="pt",
                ).to("cuda")
                logits = mod(**enc).logits.float()
                flat_ent_minus_neg[start:end] = (logits[:, ent_idx] - logits[:, neg_idx]).cpu().numpy()
                flat_ent_only[start:end] = logits[:, ent_idx].cpu().numpy()
        torch.cuda.synchronize()
        total_sec = time.perf_counter() - t0

        del mod
        gc.collect()
        torch.cuda.empty_cache()

    mat_diff = flat_ent_minus_neg.reshape(N, H)
    mat_ent = flat_ent_only.reshape(N, H)
    for j, (s0, s1, qt) in enumerate(item_slices):
        if qt == "noul":
            raw_binary_z[:, j] = mat_diff[:, s0]
        else:
            raw_score_z[:, j, : (s1 - s0)] = mat_ent[:, s0:s1]

    EXT5_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        raw_binary_z=raw_binary_z,
        raw_score_z=raw_score_z,
        total_forward_seconds=np.float32(total_sec),
        sec_per_doc=np.float32(total_sec / max(1, N)),
    )
    tmp.replace(out_npz)
    print(
        f"[exp5::{model_key}] {pid}/{split}: {N} docs x {len(items)} items ({H} hyps) in {total_sec:.2f}s "
        f"({1000.0 * total_sec / max(1, N):.1f} ms/doc)",
        flush=True,
    )
    d = np.load(out_npz)
    return {k: d[k] for k in d.files}


def fit_dev_temperature_calibration(
    raw_by_pool_dev: dict[str, dict[str, np.ndarray]],
    banks: dict,
) -> dict[str, float]:
    """Fit global `(temperature, bias)` strictly on `dev` seed_noul logits vs `dev` topic labels."""
    zs = []
    ys = []
    for pid in ("bills_20", "ohsumed_6", "ng20_10"):
        dev_lab = load_non_test_labels(pid, "dev")
        y_cls = np.asarray(dev_lab["class_idx"], dtype=int)
        tlist = topics_for_pool(pid)
        items = banks["pools"][pid]["items"]
        qid_to_idx = {it["qid"]: idx for idx, it in enumerate(items)}
        raw_z = raw_by_pool_dev[pid]["raw_binary_z"]
        for ti, t in enumerate(tlist):
            seed_j = qid_to_idx[f"{t.tid}__seed"]
            zs.append(raw_z[:, seed_j].astype(np.float64))
            ys.append((y_cls == (ti + 1)).astype(np.float64))

    z_all = np.concatenate(zs)
    y_all = np.concatenate(ys)

    def nll(params: np.ndarray) -> float:
        log_t, b = float(params[0]), float(params[1])
        inv_t = np.exp(-log_t)
        u = np.clip(z_all * inv_t + b, -30.0, 30.0)
        # Binary cross-entropy
        loss = np.mean(np.logaddexp(0.0, u) - y_all * u)
        return float(loss + 1e-4 * (log_t**2 + 0.1 * b**2))

    res = minimize(nll, x0=np.array([np.log(2.5), -1.0]), method="BFGS")
    T_hat = float(np.exp(res.x[0]))
    b_hat = float(res.x[1])

    # Also fit pure temperature (b=0) for comparison
    def nll_temp_only(params: np.ndarray) -> float:
        inv_t = np.exp(-float(params[0]))
        u = np.clip(z_all * inv_t, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, u) - y_all * u))

    res_t = minimize(nll_temp_only, x0=np.array([np.log(2.5)]), method="BFGS")
    T_only = float(np.exp(res_t.x[0]))
    return {"temperature": T_hat, "bias": b_hat, "temp_only": T_only}


def build_calibrated_logits_from_raw(
    raw_d: dict[str, np.ndarray],
    items: list[dict],
    temperature: float,
    bias: float,
) -> np.ndarray:
    """Convert raw NLI outputs into calibrated item log-odds `[N, M]` matching `calibrated_log_odds_from_item_probs`."""
    z_bin = raw_d["raw_binary_z"].astype(np.float64) / temperature + bias
    noul_probs = (1.0 / (1.0 + np.exp(-np.clip(z_bin, -20.0, 20.0)))).astype(np.float32)

    z_sc = raw_d["raw_score_z"].astype(np.float64) / temperature
    z_sc = z_sc - np.max(z_sc, axis=-1, keepdims=True)
    p_sc = np.exp(z_sc)
    p_sc = p_sc / np.maximum(np.sum(p_sc, axis=-1, keepdims=True), 1e-12)
    levels = np.arange(4, dtype=np.float64)[None, None, :]
    score_expected = (np.sum(p_sc * levels, axis=-1) / 3.0).astype(np.float32)

    return calibrated_log_odds_from_item_probs(noul_probs, score_expected, [it["qtype"] for it in items])


def evaluate_sensor_across_pools(
    logits_by_pool: dict[str, dict[str, np.ndarray]],
    pools: tuple[str, ...],
    banks: dict,
    clicks_all: dict,
    sys1_hp: Sys1Hyperparams,
) -> dict:
    """Run exact frozen Rounds 0..3 evaluation (`SafeFork` + `Weight-Only` + `Naive Rocchio`) for a given sensor."""
    all_topics = [t for pid in pools for t in topics_for_pool(pid)]
    G = len(all_topics)

    ap_prop = {r: np.zeros((G, 3)) for r in (0, 1, 2, 3)}
    ece_prop = {r: np.zeros((G, 3)) for r in (0, 1, 2, 3)}
    ap_naive_r3 = np.zeros((G, 3))
    ece_naive_r3 = np.zeros((G, 3))
    ap_wo_r3 = np.zeros((G, 3))

    f1_by_pool_r3 = {}
    f1_weighted_num = 0.0
    bound_checks = 0
    bound_violations = 0
    safe_churns = []
    unconst_churns = []
    cpu_round_ms = []

    g_idx = 0
    for pid in pools:
        tlist = topics_for_pool(pid)
        T_pool = len(tlist)
        init_map = banks["pools"][pid]["initial_active"]
        cand_map = banks["pools"][pid]["candidate_pools"]

        X_fit = logits_by_pool[pid]["fit"]
        X_eval = logits_by_pool[pid]["test"]
        cov = FitCovarianceModel(X_fit, shrinkage=sys1_hp.cov_shrinkage, ridge=sys1_hp.cov_ridge)

        eval_lab = labels_gate.load_labels(pid, "test")
        y_eval_class = np.asarray(eval_lab["class_idx"], dtype=int)
        N_eval = len(y_eval_class)

        r0_models = [fit_cov_laplace_active(X_fit, cov, init_map[t.tid], init_map[t.tid], [], T_pool, sys1_hp) for t in tlist]
        lin_pool_r3 = np.zeros((3, N_eval, T_pool), dtype=np.float32)

        for ti, t in enumerate(tlist):
            yb = (y_eval_class == (ti + 1)).astype(int)
            iA = init_map[t.tid]
            cP = cand_map[t.tid]

            p0, l0 = predict_sys1_model(r0_models[ti], X_eval, cov, use_mackay=True)
            ap0 = compute_ap(yb, l0)
            ece0 = compute_ece(yb, p0)

            for si, s_str in enumerate(("0", "1", "2")):
                ap_prop[0][g_idx, si] = ap0
                ece_prop[0][g_idx, si] = ece0

                rounds = clicks_all[t.tid]["seeds"][s_str]["rounds"]
                act = list(iA)
                act_n = list(iA)
                cum_c: list[dict] = []
                for r in (1, 2, 3):
                    cum_c = cum_c + rounds[r - 1]
                    t_cpu = time.perf_counter()
                    mp = fit_cov_laplace_active(X_fit, cov, act, iA, cum_c, T_pool, sys1_hp)
                    qp = select_births_cmi(X_fit, cov, act, cP, iA, cum_c, T_pool, sys1_hp, mp)
                    if qp:
                        act = act + qp
                        mp = fit_cov_laplace_active(X_fit, cov, act, iA, cum_c, T_pool, sys1_hp)
                    pp, lp = predict_sys1_model(mp, X_eval, cov, use_mackay=True)
                    cpu_round_ms.append((time.perf_counter() - t_cpu) * 1000.0)

                    ap_prop[r][g_idx, si] = compute_ap(yb, lp)
                    ece_prop[r][g_idx, si] = compute_ece(yb, pp)

                    mn = fit_naive_rocchio_marg_mi_round(X_fit, cov, act_n, cP, iA, cum_c, T_pool, sys1_hp)
                    act_n = list(mn["active_idx"])

                lin_pool_r3[si, :, ti] = lp
                pn, ln = predict_sys1_model(mn, X_eval, cov, use_mackay=False)
                ap_naive_r3[g_idx, si] = compute_ap(yb, ln)
                ece_naive_r3[g_idx, si] = compute_ece(yb, pn)

                mwo = fit_cov_laplace_active(X_fit, cov, iA, iA, cum_c, T_pool, sys1_hp)
                _, lwo = predict_sys1_model(mwo, X_eval, cov, use_mackay=True)
                ap_wo_r3[g_idx, si] = compute_ap(yb, lwo)

                surg = run_single_topic_surgery_comparison(r0_models, mp, ti, X_fit, X_eval, cov, sys1_hp)
                bound_checks += 1
                if not surg["safe_fork_tr"]["bound_valid"]:
                    bound_violations += 1
                safe_churns.append(surg["safe_fork_tr"]["empirical_sibling_churn"])
                unconst_churns.append(surg["unconstrained_shared"]["empirical_sibling_churn"])

            g_idx += 1

        pool_f1 = float(
            np.mean([
                compute_partition_f1(y_eval_class, coupled_partition_assign(lin_pool_r3[si], sys1_hp.other_prob_threshold), T_pool)["macro_f1_topics"]
                for si in range(3)
            ])
        )
        f1_by_pool_r3[pid] = pool_f1
        f1_weighted_num += pool_f1 * T_pool

    return {
        "ap_r3_mat": ap_prop[3],
        "ece_r3_mat": ece_prop[3],
        "round_ap": {str(r): cluster_bootstrap_mean(ap_prop[r]) for r in (0, 1, 2, 3)},
        "round_ece": {str(r): cluster_bootstrap_mean(ece_prop[r]) for r in (0, 1, 2, 3)},
        "r3_coupled_f1_topic_weighted": float(f1_weighted_num / G),
        "r3_coupled_f1_by_pool": f1_by_pool_r3,
        "r3_weight_only_ap": cluster_bootstrap_mean(ap_wo_r3),
        "r3_naive_rocchio_ap": cluster_bootstrap_mean(ap_naive_r3),
        "r3_naive_rocchio_ece": cluster_bootstrap_mean(ece_naive_r3),
        "safe_fork_bound_checks": bound_checks,
        "safe_fork_bound_violations": bound_violations,
        "safe_fork_sibling_churn": float(np.mean(safe_churns)),
        "unconstrained_sibling_churn": float(np.mean(unconst_churns)),
        "median_cpu_round_ms": float(np.median(cpu_round_ms)),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXT5_CACHE.mkdir(parents=True, exist_ok=True)

    labels_gate.verify_frozen_protocol()
    cfg = json.loads(FROZEN_CONFIG.read_text())
    sys1_hp = Sys1Hyperparams(**cfg["sys1_hp"])
    dense_hp = DenseBM25Hyperparams(**cfg["dense_hp"])
    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())
    clicks_all = json.loads((STAGE_DIR / "feedback_clicks.json").read_text())

    all_pools = ("bills_20", "ohsumed_6", "ng20_10")
    port_pools = ("ohsumed_6", "ng20_10")

    # 1. Score all splits with ModernBERT-large and DeBERTa-v3-large
    raw_store: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
    indexing_speed: dict[str, dict] = {}

    for mkey, mcfg in NLI_MODELS.items():
        raw_store[mkey] = {}
        sec_per_doc_test = {}
        for pid in all_pools:
            items = banks["pools"][pid]["items"]
            raw_store[mkey][pid] = {}
            for sp in ("fit", "dev", "test"):
                _, txts = load_docs(pid, sp)
                raw_store[mkey][pid][sp] = score_pool_split_nli_raw(mkey, mcfg, pid, sp, items, txts)
            sec_per_doc_test[pid] = float(raw_store[mkey][pid]["test"]["sec_per_doc"])
        indexing_speed[mkey] = {
            "repo": mcfg["repo"],
            "params_b": mcfg["params_b"],
            "test_sec_per_doc_by_pool": sec_per_doc_test,
            "mean_test_ms_per_doc": float(np.mean(list(sec_per_doc_test.values())) * 1000.0),
        }

    # 2. Fit zero-leakage dev calibration & construct calibrated log-odds matrices
    calib_params: dict[str, dict[str, float]] = {}
    logits_store: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    logits_uncal_store: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for mkey in NLI_MODELS:
        dev_map = {pid: raw_store[mkey][pid]["dev"] for pid in all_pools}
        cal = fit_dev_temperature_calibration(dev_map, banks)
        calib_params[mkey] = cal
        print(f"[exp5::{mkey}] Dev-fitted Platt calibration: T={cal['temperature']:.4f}, bias={cal['bias']:.4f}", flush=True)

        logits_store[mkey] = {}
        logits_uncal_store[mkey] = {}
        for pid in all_pools:
            items = banks["pools"][pid]["items"]
            logits_store[mkey][pid] = {
                sp: build_calibrated_logits_from_raw(raw_store[mkey][pid][sp], items, cal["temperature"], cal["bias"])
                for sp in ("fit", "test")
            }
            logits_uncal_store[mkey][pid] = {
                sp: build_calibrated_logits_from_raw(raw_store[mkey][pid][sp], items, 1.0, 0.0)
                for sp in ("fit", "test")
            }

    # Load Jeff-12B across all 3 pools + Jeff-4B across portability pools
    logits_jeff12 = {
        pid: {"fit": load_jeff_cache(pid, "fit")["logits"], "test": load_jeff_cache(pid, "test")["logits"]}
        for pid in all_pools
    }
    ext4_cache = OUT_DIR / "cache_exp4"
    logits_jeff4_port = {
        pid: {
            "fit": np.load(ext4_cache / f"jeff4b_{pid}_fit.npz")["logits"],
            "test": np.load(ext4_cache / f"jeff4b_{pid}_test.npz")["logits"],
        }
        for pid in port_pools
    }

    # Compute Dense+BM25 L2-LogReg on all 36 topics & 16 topics for paired tests
    def eval_dense_bm25(pools: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, float]:
        topics = [t for pid in pools for t in topics_for_pool(pid)]
        ap_d = np.zeros((len(topics), 3))
        ece_d = np.zeros((len(topics), 3))
        f1_num = 0.0
        cur = 0
        for pid in pools:
            tlist = topics_for_pool(pid)
            eb_npz = np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz")
            eb = {k: eb_npz[k] for k in eb_npz.files}
            y_cls = np.asarray(labels_gate.load_labels(pid, "test")["class_idx"], dtype=int)
            lin_d = np.zeros((3, len(y_cls), len(tlist)), dtype=np.float32)
            for ti, t in enumerate(tlist):
                yb = (y_cls == (ti + 1)).astype(int)
                for si, s_str in enumerate(("0", "1", "2")):
                    rds = clicks_all[t.tid]["seeds"][s_str]["rounds"]
                    cum_c = rds[0] + rds[1] + rds[2]
                    pd, ld = fit_predict_dense_bm25_l2logreg(eb, "test", ti, cum_c, len(tlist), dense_hp)
                    ap_d[cur, si] = compute_ap(yb, ld)
                    ece_d[cur, si] = compute_ece(yb, pd)
                    lin_d[si, :, ti] = ld
                cur += 1
            f1_p = float(
                np.mean([
                    compute_partition_f1(y_cls, coupled_partition_assign(lin_d[si], sys1_hp.other_prob_threshold), len(tlist))["macro_f1_topics"]
                    for si in range(3)
                ])
            )
            f1_num += f1_p * len(tlist)
        return ap_d, ece_d, float(f1_num / len(topics))

    ap_dense_36, ece_dense_36, f1_dense_36 = eval_dense_bm25(all_pools)
    ap_dense_16, ece_dense_16, f1_dense_16 = eval_dense_bm25(port_pools)

    # 3. Evaluate all 36 topics
    res_36_jeff12 = evaluate_sensor_across_pools(logits_jeff12, all_pools, banks, clicks_all, sys1_hp)
    res_36_mbert = evaluate_sensor_across_pools(logits_store["modernbert_large"], all_pools, banks, clicks_all, sys1_hp)
    res_36_deberta = evaluate_sensor_across_pools(logits_store["deberta_v3_large"], all_pools, banks, clicks_all, sys1_hp)
    res_36_mbert_uncal = evaluate_sensor_across_pools(logits_uncal_store["modernbert_large"], all_pools, banks, clicks_all, sys1_hp)
    res_36_deberta_uncal = evaluate_sensor_across_pools(logits_uncal_store["deberta_v3_large"], all_pools, banks, clicks_all, sys1_hp)

    # 4. Evaluate 16-topic complete ladder (`0.40B ModernBERT`, `0.44B DeBERTa`, `4B Jeff`, `12B Jeff`)
    res_16_jeff12 = evaluate_sensor_across_pools(logits_jeff12, port_pools, banks, clicks_all, sys1_hp)
    res_16_jeff4 = evaluate_sensor_across_pools(logits_jeff4_port, port_pools, banks, clicks_all, sys1_hp)
    res_16_mbert = evaluate_sensor_across_pools(logits_store["modernbert_large"], port_pools, banks, clicks_all, sys1_hp)
    res_16_deberta = evaluate_sensor_across_pools(logits_store["deberta_v3_large"], port_pools, banks, clicks_all, sys1_hp)

    # 5. Pairwise log-odds correlation with Jeff-12B across all held-out `(doc, predicate)` cells
    corr_vs_jeff12 = {}
    for mkey in NLI_MODELS:
        xs, ys = [], []
        for pid in all_pools:
            xs.append(logits_store[mkey][pid]["test"].ravel())
            ys.append(logits_jeff12[pid]["test"].ravel())
        corr_vs_jeff12[mkey] = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])

    def strip_mats(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.endswith("_mat")}

    summary = {
        "experiment": "exp5_bert_nli_vs_jev_sensor_ladder",
        "calibration_fit_on_dev": calib_params,
        "offline_gpu_indexing_speed": indexing_speed,
        "heldout_logit_pearson_r_vs_jeff12b": corr_vs_jeff12,
        "all_36_topics_r3": {
            "jeff_12b": strip_mats(res_36_jeff12),
            "modernbert_large_calibrated": strip_mats(res_36_mbert),
            "deberta_v3_large_calibrated": strip_mats(res_36_deberta),
            "modernbert_large_raw_uncalibrated_T1": {
                "r0_ece": res_36_mbert_uncal["round_ece"]["0"],
                "r3_ap": res_36_mbert_uncal["round_ap"]["3"],
                "r3_ece": res_36_mbert_uncal["round_ece"]["3"],
            },
            "deberta_v3_large_raw_uncalibrated_T1": {
                "r0_ece": res_36_deberta_uncal["round_ece"]["0"],
                "r3_ap": res_36_deberta_uncal["round_ap"]["3"],
                "r3_ece": res_36_deberta_uncal["round_ece"]["3"],
            },
            "bge_bm25_l2logreg": {
                "r3_ap": cluster_bootstrap_mean(ap_dense_36),
                "r3_ece": cluster_bootstrap_mean(ece_dense_36),
                "r3_coupled_f1_topic_weighted": f1_dense_36,
            },
            "paired_tests_36": {
                "modernbert_vs_bge_bm25": paired_cluster_test_greater(res_36_mbert["ap_r3_mat"], ap_dense_36),
                "deberta_vs_bge_bm25": paired_cluster_test_greater(res_36_deberta["ap_r3_mat"], ap_dense_36),
                "jeff12b_vs_modernbert": paired_cluster_test_greater(res_36_jeff12["ap_r3_mat"], res_36_mbert["ap_r3_mat"]),
                "jeff12b_vs_deberta": paired_cluster_test_greater(res_36_jeff12["ap_r3_mat"], res_36_deberta["ap_r3_mat"]),
            },
        },
        "ladder_16_topics_r3": {
            "bge_bm25_l2logreg_0.34b": {
                "r3_ap": cluster_bootstrap_mean(ap_dense_16),
                "r3_ece": cluster_bootstrap_mean(ece_dense_16),
                "r3_coupled_f1_topic_weighted": f1_dense_16,
            },
            "modernbert_large_0.40b": strip_mats(res_16_mbert),
            "deberta_v3_large_0.44b": strip_mats(res_16_deberta),
            "jeff_qwen_4b": strip_mats(res_16_jeff4),
            "jeff_gemma_12b": strip_mats(res_16_jeff12),
            "paired_tests_16": {
                "modernbert_vs_bge_bm25": paired_cluster_test_greater(res_16_mbert["ap_r3_mat"], ap_dense_16),
                "deberta_vs_bge_bm25": paired_cluster_test_greater(res_16_deberta["ap_r3_mat"], ap_dense_16),
                "jeff4b_vs_modernbert": paired_cluster_test_greater(res_16_jeff4["ap_r3_mat"], res_16_mbert["ap_r3_mat"]),
                "jeff4b_vs_deberta": paired_cluster_test_greater(res_16_jeff4["ap_r3_mat"], res_16_deberta["ap_r3_mat"]),
            },
        },
        "elapsed_sec": time.perf_counter() - t0,
    }

    out_path = OUT_DIR / "exp5_bert_vs_jev.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[Exp 5] Saved -> {out_path} ({summary['elapsed_sec']:.1f}s)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
