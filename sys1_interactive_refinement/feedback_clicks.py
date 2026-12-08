"""Deterministic zero-leakage relevance-feedback click stream generator (fit split ONLY).

For each (pool_id, topic_id, seed) with seed in {0, 1, 2} and rounds r = 1..5:
  - Ranks unlabeled `fit` documents using the neutral zero-shot hybrid score
    0.5 * z_fit(cos_dense) + 0.5 * z_fit(BM25_query).
  - Defines two unlabeled strata on `fit`:
      S_top: top K_top = 75 candidate `fit` docs (contains positives + sibling near-misses)
      S_bg:  remaining N_fit - K_top background `fit` docs
  - Draws 4 docs from S_top + 1 doc from S_bg without replacement in each round (5 clicks/round,
    25 clicks total after round 5), recording known inverse-propensity stratum sizes and
    revealing ONLY `fit` gold labels for those clicked docs.
  - Every method and baseline receives the EXACT SAME 5r clicked documents and labels.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from .paths import CACHE_DIR, STAGE_DIR, ensure_dirs
from .prepare_data import load_non_test_labels
from .tasks import POOLS, topics_for_pool

SEEDS = (0, 1, 2)
NUM_ROUNDS = 5
CLICKS_TOP_PER_ROUND = 4
CLICKS_BG_PER_ROUND = 1
TOP_STRATUM_SIZE = 75


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / (sd if sd > 1e-8 else 1.0)


def _seed_int(tid: str, seed: int) -> int:
    h = hashlib.sha256(f"clicks::{tid}::{seed}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def main() -> None:
    ensure_dirs()
    out_path = STAGE_DIR / "feedback_clicks.json"
    if out_path.exists():
        print(f"[feedback_clicks] Already exists: {out_path}")
        return

    all_clicks: dict[str, dict] = {}
    pos_counts_r3 = []

    for pid in POOLS:
        eb = np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz")
        fit_dense = eb["fit_dense"]
        q_dense = eb["query_dense"]
        fit_bm25 = eb["fit_bm25_q"]
        fit_lab = load_non_test_labels(pid, "fit")
        y_class = np.asarray(fit_lab["class_idx"], dtype=int)
        N_fit = len(y_class)
        K_top = min(TOP_STRATUM_SIZE, N_fit - 25)

        tlist = topics_for_pool(pid)
        for ti, t in enumerate(tlist):
            cos_s = fit_dense @ q_dense[ti]
            hyb = 0.5 * _zscore(cos_s) + 0.5 * _zscore(fit_bm25[:, ti])
            order = np.argsort(-hyb, kind="mergesort")
            top_pool = order[:K_top].tolist()
            bg_pool = order[K_top:].tolist()
            y_bin = (y_class == (ti + 1)).astype(int)

            topic_seeds = {}
            for s in SEEDS:
                rng = np.random.default_rng(_seed_int(t.tid, s))
                top_perm = rng.permutation(top_pool).tolist()
                bg_perm = rng.permutation(bg_pool).tolist()
                rounds = []
                for r in range(NUM_ROUNDS):
                    r_top = top_perm[r * CLICKS_TOP_PER_ROUND : (r + 1) * CLICKS_TOP_PER_ROUND]
                    r_bg = bg_perm[r * CLICKS_BG_PER_ROUND : (r + 1) * CLICKS_BG_PER_ROUND]
                    items = []
                    for idx in r_top:
                        items.append({
                            "doc_idx": int(idx),
                            "doc_id": fit_lab["doc_ids"][int(idx)],
                            "y": int(y_bin[int(idx)]),
                            "stratum": "top",
                            "stratum_size": int(len(top_pool)),
                        })
                    for idx in r_bg:
                        items.append({
                            "doc_idx": int(idx),
                            "doc_id": fit_lab["doc_ids"][int(idx)],
                            "y": int(y_bin[int(idx)]),
                            "stratum": "bg",
                            "stratum_size": int(len(bg_pool)),
                        })
                    rounds.append(items)
                pos_r3 = sum(it["y"] for rnd in rounds[:3] for it in rnd)
                pos_counts_r3.append(pos_r3)
                topic_seeds[str(s)] = {
                    "top_stratum_size": int(len(top_pool)),
                    "bg_stratum_size": int(len(bg_pool)),
                    "n_fit": int(N_fit),
                    "rounds": rounds,
                }
            all_clicks[t.tid] = {"pool_id": pid, "topic_idx": ti, "seeds": topic_seeds}

    out_path.write_text(json.dumps(all_clicks, indent=1, sort_keys=True))
    print(
        f"[feedback_clicks] Wrote {out_path}; mean positives at Round 3 (15 clicks) = "
        f"{np.mean(pos_counts_r3):.2f} (min={min(pos_counts_r3)}, max={max(pos_counts_r3)})"
    )


if __name__ == "__main__":
    main()
