"""Unit tests proving zero test-split leakage, split disjointness, and protocol-freeze gating."""

from __future__ import annotations

import ast
import json
import re
import pytest

from sys1_interactive_refinement import labels_gate
from sys1_interactive_refinement.paths import CODE_DIR, DATA_DIR
from sys1_interactive_refinement.prepare_data import load_docs, load_non_test_labels
from sys1_interactive_refinement.tasks import POOLS

NON_TEST_MODULES = (
    "prepare_data.py",
    "propose_predicates.py",
    "embed_bm25.py",
    "feedback_clicks.py",
    "jeff_engine.py",
    "sys1_method.py",
    "dense_bm25_baselines.py",
    "llm_baselines.py",
    "evaluator.py",
    "run_dev.py",
    "freeze_protocol.py",
)


def test_non_test_modules_never_import_labels_gate():
    for fname in NON_TEST_MODULES:
        p = CODE_DIR / fname
        src = p.read_text()
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "labels_gate" not in alias.name, f"{fname} imports labels_gate!"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "labels_gate" not in mod, f"{fname} imports from labels_gate!"


def test_load_non_test_labels_refuses_test():
    with pytest.raises(ValueError, match="strictly forbids"):
        load_non_test_labels("bills_20", "test")


def test_labels_gate_blocks_test_until_valid_freeze(tmp_path, monkeypatch):
    fake_proto = tmp_path / "PROTOCOL_FROZEN.md"
    fake_hash = tmp_path / "PROTOCOL_FROZEN.sha256"
    monkeypatch.setattr(labels_gate, "FROZEN_PROTOCOL", fake_proto)
    monkeypatch.setattr(labels_gate, "FROZEN_HASH", fake_hash)

    with pytest.raises(RuntimeError, match="TEST SPLIT LOCKED"):
        labels_gate.load_labels("bills_20", "test")

    fake_proto.write_text("protocol v1")
    fake_hash.write_text("0000badhash  PROTOCOL_FROZEN.md\n")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        labels_gate.load_labels("bills_20", "test")


def test_corpus_splits_strictly_disjoint_and_chronological():
    assert (DATA_DIR / "manifest.json").exists(), "Run prepare_data first"
    for pid in POOLS:
        seen_ids = set()
        seen_texts = set()
        split_ids = {}
        for sp in ("fit", "dev", "test"):
            ids, txts = load_docs(pid, sp)
            split_ids[sp] = ids
            for did, txt in zip(ids, txts):
                assert did not in seen_ids, f"Overlap ID {did} in {pid}/{sp}"
                norm = re.sub(r"\s+", " ", txt.strip().lower())
                assert norm not in seen_texts, f"Overlap text in {pid}/{sp}"
                seen_ids.add(did)
                seen_texts.add(norm)

        if pid == "bills_20":
            for did in split_ids["fit"]:
                assert int(did.split("_")[1].split("-")[0]) in (110, 111)
            for did in split_ids["dev"]:
                assert int(did.split("_")[1].split("-")[0]) == 112
            for did in split_ids["test"]:
                assert int(did.split("_")[1].split("-")[0]) in (113, 114)
        elif pid == "ohsumed_6":
            assert all(did.startswith("ohs_87_") for did in split_ids["fit"] + split_ids["dev"])
            assert all(did.startswith("ohs_88_91_") for did in split_ids["test"])
        elif pid == "ng20_10":
            assert all(did.startswith("ng_tr_") for did in split_ids["fit"] + split_ids["dev"])
            assert all(did.startswith("ng_te_") for did in split_ids["test"])
