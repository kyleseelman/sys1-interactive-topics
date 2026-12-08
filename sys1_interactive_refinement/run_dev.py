"""Run Dev Pilot & Fair Hyperparameter Selection on `dev` ONLY (NEVER touches `test`)."""

from __future__ import annotations

from dataclasses import asdict
import json
import numpy as np

from .dense_bm25_baselines import DenseBM25Hyperparams, fit_predict_dense_bm25_l2logreg, fit_predict_dense_bm25_rocchio
from .evaluator import evaluate_all_methods
from .jeff_engine import load_jeff_cache
from .llm_baselines import RankSteerHyperparams, fit_predict_ranksteer
from .metrics_stats import compute_ap, compute_partition_f1
from .paths import CACHE_DIR, DEV_DIR, STAGE_DIR, ensure_dirs
from .prepare_data import load_non_test_labels
from .sys1_method import (
    FitCovarianceModel,
    Sys1Hyperparams,
    coupled_partition_assign,
    fit_cov_laplace_active,
    predict_sys1_model,
    select_births_cmi,
)
from .tasks import POOLS, TOPICS, topics_for_pool


def tune_on_dev() -> tuple[Sys1Hyperparams, DenseBM25Hyperparams, RankSteerHyperparams, dict]:
    """Tune regularization/threshold scalars on `dev` Round 3 AP / F1 fairly for BOTH baselines and proposed."""
    clicks_all = json.loads((STAGE_DIR / "feedback_clicks.json").read_text())
    banks = json.loads((STAGE_DIR / "predicate_banks.json").read_text())
    dev_labels = {pid: load_non_test_labels(pid, "dev") for pid in POOLS}

    eb_by_pool = {pid: {k: v for k, v in np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz").items()} for pid in POOLS}
    rs_fit_by_pool = {pid: {k: v for k, v in np.load(CACHE_DIR / "ranksteer" / f"{pid}_fit.npz").items()} for pid in POOLS}
    rs_dev_by_pool = {pid: {k: v for k, v in np.load(CACHE_DIR / "ranksteer" / f"{pid}_dev.npz").items()} for pid in POOLS}

    # 1. Tune Critical Kill Baseline #1 (`Dense+BM25-L2LogReg` & `Dense+BM25-Rocchio`) on `dev` Round 3 AP!
    best_dlr_ap = -1.0
    best_dense_hp = DenseBM25Hyperparams()
    dlr_grid_log = []
    for l2_reg in (0.25, 0.5, 1.0, 2.0, 4.0):
        for lex_scale in (0.3, 0.6, 1.0):
            for ht_eta in (0.0, 0.75):
                cand_hp = DenseBM25Hyperparams(l2_reg=l2_reg, lex_scale=lex_scale, ht_likelihood_eta=ht_eta)
                aps = []
                for pid in POOLS:
                    tlist = topics_for_pool(pid)
                    yc = np.asarray(dev_labels[pid]["class_idx"], dtype=int)
                    for ti, t in enumerate(tlist):
                        yb = (yc == (ti + 1)).astype(int)
                        for s_str in ("0", "1", "2"):
                            c15 = [it for rnd in clicks_all[t.tid]["seeds"][s_str]["rounds"][:3] for it in rnd]
                            _, lin = fit_predict_dense_bm25_l2logreg(eb_by_pool[pid], "dev", ti, c15, len(tlist), cand_hp)
                            aps.append(compute_ap(yb, lin))
                m_ap = float(np.mean(aps))
                dlr_grid_log.append({"l2_reg": l2_reg, "lex_scale": lex_scale, "ht_eta": ht_eta, "dev_r3_ap": m_ap})
                if m_ap > best_dlr_ap:
                    best_dlr_ap = m_ap
                    best_dense_hp = cand_hp

    best_roc_ap = -1.0
    for r_pos, r_neg in ((0.6, 0.25), (0.8, 0.35), (1.2, 0.5)):
        cand_hp = DenseBM25Hyperparams(
            l2_reg=best_dense_hp.l2_reg,
            lex_scale=best_dense_hp.lex_scale,
            ht_likelihood_eta=best_dense_hp.ht_likelihood_eta,
            rocchio_pos=r_pos,
            rocchio_neg=r_neg,
        )
        aps = []
        for pid in POOLS:
            tlist = topics_for_pool(pid)
            yc = np.asarray(dev_labels[pid]["class_idx"], dtype=int)
            for ti, t in enumerate(tlist):
                yb = (yc == (ti + 1)).astype(int)
                for s_str in ("0", "1", "2"):
                    c15 = [it for rnd in clicks_all[t.tid]["seeds"][s_str]["rounds"][:3] for it in rnd]
                    _, lin = fit_predict_dense_bm25_rocchio(eb_by_pool[pid], "dev", ti, c15, len(tlist), cand_hp)
                    aps.append(compute_ap(yb, lin))
        m_ap = float(np.mean(aps))
        if m_ap > best_roc_ap:
            best_roc_ap = m_ap
            best_dense_hp = cand_hp

    # 2. Tune `RankSteer-LLM` steering strength `steer_alpha` on `dev` Round 3 AP!
    best_rs_ap = -1.0
    best_rs_hp = RankSteerHyperparams()
    rs_grid_log = []
    for alpha in (2.0, 5.0, 8.0, 12.0, 18.0):
        cand_rs = RankSteerHyperparams(steer_alpha=alpha)
        aps = []
        for pid in POOLS:
            tlist = topics_for_pool(pid)
            yc = np.asarray(dev_labels[pid]["class_idx"], dtype=int)
            for ti, t in enumerate(tlist):
                yb = (yc == (ti + 1)).astype(int)
                for s_str in ("0", "1", "2"):
                    c15 = [it for rnd in clicks_all[t.tid]["seeds"][s_str]["rounds"][:3] for it in rnd]
                    _, lin = fit_predict_ranksteer(rs_fit_by_pool[pid], rs_dev_by_pool[pid], ti, c15, len(tlist), cand_rs)
                    aps.append(compute_ap(yb, lin))
        m_ap = float(np.mean(aps))
        rs_grid_log.append({"steer_alpha": alpha, "dev_r3_ap": m_ap})
        if m_ap > best_rs_ap:
            best_rs_ap = m_ap
            best_rs_hp = cand_rs

    # 3. Tune Proposed System-1 (`reg_lambda`, `cmi_min_gain`, `other_prob_threshold`) on `dev` Round 3!
    jeff_fit_by_pool = {pid: load_jeff_cache(pid, "fit")["logits"] for pid in POOLS}
    jeff_dev_by_pool = {pid: load_jeff_cache(pid, "dev")["logits"] for pid in POOLS}
    cov_by_pool = {pid: FitCovarianceModel(jeff_fit_by_pool[pid], 0.15, 0.05) for pid in POOLS}

    best_sys1_ap = -1.0
    best_sys1_hp = Sys1Hyperparams()
    sys1_grid_log = []
    for reg_lam in (1.5, 2.0, 3.0):
        for wilks_sc in (0.35, 0.50, 0.75):
            cand_s1 = Sys1Hyperparams(reg_lambda=reg_lam, wilks_scale=wilks_sc)
            aps = []
            for pid in POOLS:
                tlist = topics_for_pool(pid)
                yc = np.asarray(dev_labels[pid]["class_idx"], dtype=int)
                pbank = banks["pools"][pid]
                Xf, Xd, cov = jeff_fit_by_pool[pid], jeff_dev_by_pool[pid], cov_by_pool[pid]
                for ti, t in enumerate(tlist):
                    yb = (yc == (ti + 1)).astype(int)
                    init_A = pbank["initial_active"][t.tid]
                    cand_P = pbank["candidate_pools"][t.tid]
                    for s_str in ("0", "1", "2"):
                        s_rounds = clicks_all[t.tid]["seeds"][s_str]["rounds"]
                        act = list(init_A)
                        cum = []
                        for r in (1, 2, 3):
                            cum = cum + s_rounds[r - 1]
                            mc = fit_cov_laplace_active(Xf, cov, act, init_A, cum, len(tlist), cand_s1)
                            bq = select_births_cmi(Xf, cov, act, cand_P, init_A, cum, len(tlist), cand_s1, mc)
                            if bq:
                                act = act + bq
                                mc = fit_cov_laplace_active(Xf, cov, act, init_A, cum, len(tlist), cand_s1)
                        _, lin = predict_sys1_model(mc, Xd, cov, use_mackay=True)
                        aps.append(compute_ap(yb, lin))
            m_ap = float(np.mean(aps))
            sys1_grid_log.append({"reg_lambda": reg_lam, "wilks_scale": wilks_sc, "dev_r3_ap": m_ap})
            if m_ap > best_sys1_ap:
                best_sys1_ap = m_ap
                best_sys1_hp = cand_s1

    # Tune coupled partition `other_prob_threshold` on `dev` Round 3 macro-F1
    best_f1 = -1.0
    best_tau = 0.22
    for tau in (0.15, 0.20, 0.25, 0.30, 0.35):
        cand_s1 = Sys1Hyperparams(
            reg_lambda=best_sys1_hp.reg_lambda,
            wilks_scale=best_sys1_hp.wilks_scale,
            other_prob_threshold=tau,
        )
        f1s = []
        for pid in POOLS:
            tlist = topics_for_pool(pid)
            yc = np.asarray(dev_labels[pid]["class_idx"], dtype=int)
            pbank = banks["pools"][pid]
            Xf, Xd, cov = jeff_fit_by_pool[pid], jeff_dev_by_pool[pid], cov_by_pool[pid]
            for s_str in ("0", "1", "2"):
                mat = np.zeros((len(yc), len(tlist)), dtype=np.float32)
                for ti, t in enumerate(tlist):
                    init_A = pbank["initial_active"][t.tid]
                    cand_P = pbank["candidate_pools"][t.tid]
                    s_rounds = clicks_all[t.tid]["seeds"][s_str]["rounds"]
                    act = list(init_A)
                    cum = []
                    for r in (1, 2, 3):
                        cum = cum + s_rounds[r - 1]
                        mc = fit_cov_laplace_active(Xf, cov, act, init_A, cum, len(tlist), cand_s1)
                        bq = select_births_cmi(Xf, cov, act, cand_P, init_A, cum, len(tlist), cand_s1, mc)
                        if bq:
                            act = act + bq
                            mc = fit_cov_laplace_active(Xf, cov, act, init_A, cum, len(tlist), cand_s1)
                    _, mat[:, ti] = predict_sys1_model(mc, Xd, cov, use_mackay=True)
                pred_c = coupled_partition_assign(mat, tau)
                f1s.append(compute_partition_f1(yc, pred_c, len(tlist))["macro_f1_topics"])
        mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_tau = tau

    best_sys1_hp.other_prob_threshold = best_tau
    tuning_log = {
        "dense_bm25_grid": dlr_grid_log,
        "ranksteer_grid": rs_grid_log,
        "sys1_grid": sys1_grid_log,
        "selected_sys1_hp": asdict(best_sys1_hp),
        "selected_dense_hp": asdict(best_dense_hp),
        "selected_ranksteer_hp": asdict(best_rs_hp),
    }
    return best_sys1_hp, best_dense_hp, best_rs_hp, tuning_log


def main() -> None:
    ensure_dirs()
    out_path = DEV_DIR / "dev_results.json"
    sys1_hp, dense_hp, rs_hp, tuning_log = tune_on_dev()
    dev_labels = {pid: load_non_test_labels(pid, "dev") for pid in POOLS}
    dev_eval = evaluate_all_methods("dev", dev_labels, sys1_hp, dense_hp, rs_hp)
    dev_eval["tuning_log"] = tuning_log
    out_path.write_text(json.dumps(dev_eval, indent=2))

    print("=== DEV PILOT ROUND-3 SUMMARY (15 CLICKS) ===")
    for m, lc in dev_eval["learning_curves"].items():
        print(
            f"  {m:28s} | R0 AP={lc['macro_ap_by_round'][0]:.4f} -> R3 AP={lc['macro_ap_by_round'][3]:.4f} "
            f"-> R5 AP={lc['macro_ap_by_round'][5]:.4f} | R3 ECE={lc['ece_by_round'][3]:.4f} | "
            f"R3 Part-F1={lc['partition_f1_mean_by_round'][3]:.4f}"
        )
    print("Primary Dev Deltas at Round 3:")
    for k, v in dev_eval["primary_tests_round3"].items():
        print(f"  {k:44s}: delta={v['delta_mean']:+.4f} CI={v['ci95']} p1={v['p_onesided']:.4g}")


if __name__ == "__main__":
    main()
