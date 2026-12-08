"""Unit test verifying shared-prefix KV-cache probability equivalence (< 1e-2) vs uncached single-call Jeff."""

from __future__ import annotations

import sys
import torch

from sys1_interactive_refinement.jeff_engine import JEFF_REPO, JEFF_REV, PrefixCachedJeffScorer
from sys1_interactive_refinement.paths import CODE_DIR, gpu_lock

VENDOR_SRC = CODE_DIR / "vendor" / "jeff_v1_1_1" / "src"
if str(VENDOR_SRC) not in sys.path:
    sys.path.insert(0, str(VENDOR_SRC))


def test_prefix_kv_cache_matches_uncached_within_1e2():
    from jeff.prompting import render_prompt

    items = [
        {
            "qid": f"noul_{i}",
            "qtype": "noul",
            "instructions": f"Criterion {i}: Does this legislative summary establish federal drug price negotiation or Medicare Part D coverage rules?",
            "criteria": {"true": "Yes, directly.", "false": "No."},
        }
        for i in range(12)
    ] + [
        {
            "qid": f"score_{j}",
            "qtype": "score",
            "instructions": f"Rubric {j}: How central is healthcare insurance or pharmaceutical regulation to this text?",
            "criteria": ["unrelated", "tangential", "substantial", "primary focus"],
        }
        for j in range(4)
    ]

    tricky_doc = (
        'Medicare "Part D" Cost-Containment Act of 2011 — Sec. 102(a):\n'
        "Requires the Secretary of Health & Human Services to negotiate manufacturer rebates "
        "for dual-eligible beneficiaries, excluding inpatient hospital construction grants."
    )

    with gpu_lock():
        scorer = PrefixCachedJeffScorer(JEFF_REPO, JEFF_REV, commit=False)
        compiled = scorer.compile_question_bank(items)

        # 1. Verify exact byte-for-byte string rendering parity against Jeff's `render_prompt`
        import json
        doc_json = json.dumps(tricky_doc, ensure_ascii=False)
        for it, comp in zip(items, compiled):
            q_spec = {"type": it["qtype"], "instructions": it["instructions"], "criteria": it["criteria"]}
            want_str = render_prompt(scorer.tok, scorer.jm.row(tricky_doc, q_spec, it["qid"]))
            got_str = comp["pre"] + doc_json + comp["post"]
            assert got_str == want_str, f"Prompt mismatch for {it['qid']}"

        # 2. Verify KV-prefix-cached probabilities match uncached single-call Jeff within 1e-2
        uncached = scorer.score_single_doc_uncached(tricky_doc, items)
        cached, stats = scorer.score_single_doc_prefix_cached(tricky_doc, compiled, chunk_q=8)
        del scorer
        torch.cuda.empty_cache()

    assert stats["lcp_tokens"] > 30
    diffs = []
    for it in items:
        qid = it["qid"]
        if it["qtype"] == "noul":
            diffs.append(abs(cached[qid]["noul"] - uncached[qid]["noul"]))
        else:
            for k, pv in uncached[qid]["probabilities"].items():
                diffs.append(abs(cached[qid]["probabilities"][k] - pv))
    assert max(diffs) < 1e-2, f"Prefix-KV cached probability diff {max(diffs):.6f} >= 1e-2"
