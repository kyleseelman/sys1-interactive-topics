"""Strict zero-leakage gate for held-out test gold labels.

Test split gold labels CANNOT be loaded unless PROTOCOL_FROZEN.md and PROTOCOL_FROZEN.sha256
both exist on disk and their SHA-256 digest matches. No proposer, feature extractor,
combiner, or dev-tuning module may import this module (enforced by unit tests).
"""

from __future__ import annotations

import json

from .paths import DATA_DIR, FROZEN_HASH, FROZEN_PROTOCOL, sha256_file


def verify_frozen_protocol() -> str:
    if not FROZEN_PROTOCOL.exists() or not FROZEN_HASH.exists():
        raise RuntimeError(
            "TEST SPLIT LOCKED: PROTOCOL_FROZEN.md and PROTOCOL_FROZEN.sha256 must exist before reading test labels."
        )
    recorded = FROZEN_HASH.read_text().strip().split()[0]
    actual = sha256_file(FROZEN_PROTOCOL)
    if recorded != actual:
        raise RuntimeError(
            f"TEST SPLIT LOCKED: PROTOCOL_FROZEN.md SHA-256 mismatch (recorded {recorded} != actual {actual})."
        )
    return actual


def load_labels(pool_id: str, split: str) -> dict:
    """Return {'doc_ids': [...], 'class_idx': [0..T], 'topic_ids': [t1..tT]} where 0 = Other."""
    if split == "test":
        verify_frozen_protocol()
    p = DATA_DIR / "labels" / pool_id / f"{split}.json"
    return json.loads(p.read_text())
