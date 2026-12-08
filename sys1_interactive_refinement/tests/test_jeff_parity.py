"""Unit tests for Jeff-1.0 DecisionHead, serving_rule temperatures, and official smoke_expected.json parity."""

from __future__ import annotations

import json
import sys
import torch

from sys1_interactive_refinement.paths import CODE_DIR, gpu_lock

VENDOR_SRC = CODE_DIR / "vendor" / "jeff_v1_1_1" / "src"
if str(VENDOR_SRC) not in sys.path:
    sys.path.insert(0, str(VENDOR_SRC))


def test_decision_head_softcap_and_serving_rule_cpu():
    from jeff.head import DecisionHead
    from jeff.typesafe import apply_rule

    head = DecisionHead(d_model=8, k_slots=16, softcap=30.0)
    with torch.no_grad():
        head.base_rows.normal_(0, 1.0)
        head.mu.normal_(0, 0.5)
        head.sigma.uniform_(0.5, 1.5)
        head.delta.weight.normal_(0, 0.2)
        head.delta.bias.normal_(0, 0.1)

    h = torch.randn(4, 8)
    got = head(h)
    z0 = 30.0 * torch.tanh((h @ head.base_rows.T) / 30.0)
    std_h = (h - head.mu) / head.sigma
    want = z0 + (std_h @ head.delta.weight.T + head.delta.bias)
    assert torch.allclose(got, want, atol=1e-6)

    # Verify temperature scaling preserves 0.5 and softens away from 0/1 when T > 1
    rule_no_commit = {"noul_t": 1.1345, "score_t": 1.1345, "choice_t": 1.1912}
    res_noul = apply_rule("noul", {"yes": 0.434312, "no": 1.0 - 0.434312}, rule_no_commit)
    assert 0.434312 < res_noul["yes"] < 0.50  # softened toward 0.5, NOT snapped to 0.199!

    rule_commit = {**rule_no_commit, "noul_edge": 0.0}
    res_commit = apply_rule("noul", {"yes": 0.434312, "no": 1.0 - 0.434312}, rule_commit)
    assert abs(res_commit["yes"] - 0.199) < 1e-9


def test_jeff_medium_official_smoke_parity_gpu():
    from jeff.model import JeffModel

    smoke_expected = json.loads(
        (CODE_DIR / "vendor" / "jeff_v1_1_1" / "scripts" / "smoke_expected.json").read_text()
    )
    req_state = {
        "ticket": "I was charged twice for order #4411 and want the second charge refunded.",
        "customer_tier": "gold",
    }
    req_qs = {
        "route": {
            "type": "choice",
            "instructions": "Which team should handle this ticket?",
            "criteria": {
                "billing": "Payments, charges and refunds",
                "technical": "Bugs and outages",
                "shipping": "Delivery problems",
            },
        },
        "urgent": {
            "type": "noul",
            "instructions": "Does this ticket need a reply today?",
            "criteria": {"true": "A reply is needed today", "false": "It can wait"},
        },
        "severity": {
            "type": "score",
            "instructions": "How severe is the customer's problem?",
            "criteria": ["trivial", "minor", "moderate", "serious", "critical"],
        },
    }

    with gpu_lock():
        jm = JeffModel(
            "jgeuter/Jeff-1.0-Medium",
            revision="1fcdb4d648eec28c4f95f2a1cf2fd0e456a556cb",
            commit=False,
        )
        ans = jm.decide(req_state, req_qs)
        del jm
        torch.cuda.empty_cache()

    ref = smoke_expected["Jeff-1.0-Medium"]["no-commit"]
    diffs = [abs(ans["urgent"]["noul"] - ref["urgent"]["noul"])]
    for key in ("route", "severity"):
        for opt, p_ref in ref[key]["probabilities"].items():
            diffs.append(abs(ans[key]["probabilities"][opt] - p_ref))
    assert max(diffs) < 1e-2, f"Max diff {max(diffs):.6f} >= 1e-2"
