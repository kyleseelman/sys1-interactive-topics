"""Canonical directory paths, SHA-256 helpers, and cross-agent file locks."""

from __future__ import annotations

import fcntl
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / "sys1_interactive_refinement"
RESULTS_DIR = REPO_ROOT / "results" / "sys1-interactive-refinement-20261117"
DATA_DIR = RESULTS_DIR / "data"
STAGE_DIR = RESULTS_DIR / "stage"
CACHE_DIR = RESULTS_DIR / "cache"
DEV_DIR = RESULTS_DIR / "dev"
TEST_DIR = RESULTS_DIR / "test"
PLOTS_DIR = RESULTS_DIR / "plots"

FROZEN_CONFIG = RESULTS_DIR / "FROZEN_CONFIG.json"
FROZEN_PROTOCOL = RESULTS_DIR / "PROTOCOL_FROZEN.md"
FROZEN_HASH = RESULTS_DIR / "PROTOCOL_FROZEN.sha256"

GPU_LOCK_PATH = "/tmp/archivist_gpu.lock"
HF_LOCK_PATH = "/tmp/hf_download.lock"


def ensure_dirs() -> None:
    for d in (RESULTS_DIR, DATA_DIR, STAGE_DIR, CACHE_DIR, DEV_DIR, TEST_DIR, PLOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextmanager
def file_lock(lock_path: str):
    os.makedirs(os.path.dirname(lock_path) or "/tmp", exist_ok=True)
    with open(lock_path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@contextmanager
def gpu_lock():
    with file_lock(GPU_LOCK_PATH):
        yield


@contextmanager
def hf_lock():
    with file_lock(HF_LOCK_PATH):
        yield
