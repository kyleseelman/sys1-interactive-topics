"""Build and checkpoint strict 3-way (fit / dev / test) pools and label-free document stores.

Resumable: skips if data/manifest.json already exists.
Enforces:
  - Zero document ID and normalized-text overlap across fit, dev, and test within every pool.
  - Chronological split on bills_20: Congress 110-111 -> fit, Congress 112 -> dev, Congress 113-114 -> test.
  - Standard bydate train/test boundary on ng20_10 (fit/dev disjoint from train; test from held-out bydate test).
  - Chronological split on ohsumed_6: 1987 -> fit/dev (disjoint), 1988-1991 -> test.
  - Mutually exclusive coupled partition ground truth c*(d) in {0 (Other), 1..T} on every document.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict

import numpy as np

from .paths import DATA_DIR, ensure_dirs, hf_lock, sha256_file
from .tasks import POOLS, TOPICS, topics_for_pool

OHSUMED_NEAR_MISS_OTHER = {
    "Coronary Disease",
    "Arrhythmia",
    "Hypertension",
    "Heart Failure, Congestive",
    "Colonic Neoplasms",
    "Prostatic Neoplasms",
    "Asthma",
    "Lung Diseases, Obstructive",
}


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _truncate_words(s: str, max_words: int = 450) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    words = s.split(" ")
    if len(words) > max_words:
        return " ".join(words[:max_words])
    return s


def _major_mesh_set(mesh_str: str) -> set[str]:
    out = set()
    for part in (mesh_str or "").split(";"):
        part = part.strip()
        if "*" in part:
            base = part.split("/")[0].replace("*", "").strip()
            if base:
                out.add(base)
    return out


def _sample_balanced(
    by_class: dict[int, list[tuple[str, str]]],
    n_per_topic: int,
    n_other: int,
    T: int,
    rng: np.random.Generator,
    seen_texts: set[str],
) -> tuple[list[dict], list[int]]:
    docs, labels = [], []
    for c in range(1, T + 1):
        cands = []
        local_seen = set()
        for did, txt in by_class[c]:
            nt = _norm_text(txt)
            if nt not in seen_texts and nt not in local_seen:
                local_seen.add(nt)
                cands.append((did, txt))
        if len(cands) < n_per_topic:
            raise RuntimeError(f"Class {c} has only {len(cands)} candidates, need {n_per_topic}")
        idx = rng.choice(len(cands), size=n_per_topic, replace=False)
        for i in sorted(idx):
            did, txt = cands[i]
            seen_texts.add(_norm_text(txt))
            docs.append({"id": did, "text": txt})
            labels.append(c)
    cands0 = []
    local_seen0 = set()
    for did, txt in by_class[0]:
        nt = _norm_text(txt)
        if nt not in seen_texts and nt not in local_seen0:
            local_seen0.add(nt)
            cands0.append((did, txt))
    if len(cands0) < n_other:
        raise RuntimeError(f"Other class has only {len(cands0)} candidates, need {n_other}")
    idx0 = rng.choice(len(cands0), size=n_other, replace=False)
    for i in sorted(idx0):
        did, txt = cands0[i]
        seen_texts.add(_norm_text(txt))
        docs.append({"id": did, "text": txt})
        labels.append(0)
    # Deterministic shuffle so docs are not ordered by class!
    perm = rng.permutation(len(docs))
    docs = [docs[p] for p in perm]
    labels = [int(labels[p]) for p in perm]
    return docs, labels


def build_bills_20() -> dict[str, tuple[list[dict], list[int]]]:
    from datasets import concatenate_datasets, load_dataset

    pspec = POOLS["bills_20"]
    tlist = topics_for_pool("bills_20")
    key_to_c = {t.gold_key: idx + 1 for idx, t in enumerate(tlist)}
    macro_set = set(pspec.macro_groups)

    with hf_lock():
        ds = concatenate_datasets(
            [load_dataset("zli12321/Bills", split="train"), load_dataset("zli12321/Bills", split="test")]
        )

    buckets: dict[str, dict[int, list[tuple[str, str]]]] = {
        sp: defaultdict(list) for sp in ("fit", "dev", "test")
    }
    seen_ids = set()
    for row in ds:
        did = str(row["id"])
        if did in seen_ids:
            continue
        seen_ids.add(did)
        summary = _truncate_words(str(row["summary"] or ""), max_words=420)
        if len(summary) < 60:
            continue
        cong = int(did.split("-")[0])
        if cong in (110, 111):
            sp = "fit"
        elif cong == 112:
            sp = "dev"
        elif cong in (113, 114):
            sp = "test"
        else:
            continue
        pair = (str(row["topic"]), str(row["subtopic"]))
        if pair in key_to_c:
            c = key_to_c[pair]
            buckets[sp][c].append((f"bills_{did}", summary))
        else:
            # Prefer hard near-miss Other bills from the SAME 5 macro-topics (other subtopics) + general bills
            if str(row["topic"]) in macro_set or hash(did) % 4 == 0:
                buckets[sp][0].append((f"bills_{did}", summary))

    rng = np.random.default_rng(20261117 + 1)
    seen_texts: set[str] = set()
    T = len(tlist)
    return {
        "fit": _sample_balanced(buckets["fit"], pspec.fit_per_topic, pspec.fit_other, T, rng, seen_texts),
        "dev": _sample_balanced(buckets["dev"], pspec.dev_per_topic, pspec.dev_other, T, rng, seen_texts),
        "test": _sample_balanced(buckets["test"], pspec.test_per_topic, pspec.test_other, T, rng, seen_texts),
    }


def build_ng20_10() -> dict[str, tuple[list[dict], list[int]]]:
    from sklearn.datasets import fetch_20newsgroups

    pspec = POOLS["ng20_10"]
    tlist = topics_for_pool("ng20_10")
    key_to_c = {t.gold_key: idx + 1 for idx, t in enumerate(tlist)}

    with hf_lock():
        tr = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
        te = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))

    rng = np.random.default_rng(20261117 + 2)
    tr_by_c: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for i, (txt_raw, y) in enumerate(zip(tr.data, tr.target)):
        txt = _truncate_words(txt_raw, max_words=420)
        if len(txt) < 60:
            continue
        gname = tr.target_names[int(y)]
        c = key_to_c.get(gname, 0)
        tr_by_c[c].append((f"ng_tr_{i}", txt))

    # Deterministic partition of official train into disjoint fit and dev candidate pools
    fit_by_c: dict[int, list[tuple[str, str]]] = defaultdict(list)
    dev_by_c: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for c, items in tr_by_c.items():
        perm = rng.permutation(len(items))
        cut = int(round(0.65 * len(items)))
        for idx in perm[:cut]:
            fit_by_c[c].append(items[idx])
        for idx in perm[cut:]:
            dev_by_c[c].append(items[idx])

    te_by_c: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for i, (txt_raw, y) in enumerate(zip(te.data, te.target)):
        txt = _truncate_words(txt_raw, max_words=420)
        if len(txt) < 60:
            continue
        gname = te.target_names[int(y)]
        c = key_to_c.get(gname, 0)
        te_by_c[c].append((f"ng_te_{i}", txt))

    seen_texts: set[str] = set()
    T = len(tlist)
    return {
        "fit": _sample_balanced(fit_by_c, pspec.fit_per_topic, pspec.fit_other, T, rng, seen_texts),
        "dev": _sample_balanced(dev_by_c, pspec.dev_per_topic, pspec.dev_other, T, rng, seen_texts),
        "test": _sample_balanced(te_by_c, pspec.test_per_topic, pspec.test_other, T, rng, seen_texts),
    }


def build_ohsumed_6() -> dict[str, tuple[list[dict], list[int]]]:
    from datasets import load_dataset

    pspec = POOLS["ohsumed_6"]
    tlist = topics_for_pool("ohsumed_6")
    key_to_c = {t.gold_key: idx + 1 for idx, t in enumerate(tlist)}
    target_set = set(key_to_c.keys())

    with hf_lock():
        ohs = load_dataset("ohsumed")

    rng = np.random.default_rng(20261117 + 3)

    def extract_pool(rows, prefix: str) -> dict[int, list[tuple[str, str]]]:
        by_c: dict[int, list[tuple[str, str]]] = defaultdict(list)
        seen_ui = set()
        for r in rows:
            ui = str(r["medline_ui"])
            if ui in seen_ui:
                continue
            seen_ui.add(ui)
            ab = (r["abstract"] or "").strip()
            ti = (r["title"] or "").strip()
            if len(ab) < 80:
                continue
            txt = _truncate_words(f"{ti} {ab}", max_words=420)
            maj = _major_mesh_set(r["mesh_terms"])
            hits = maj & target_set
            if len(hits) == 1:
                only = next(iter(hits))
                by_c[key_to_c[only]].append((f"ohs_{prefix}_{ui}", txt))
            elif len(hits) == 0 and (maj & OHSUMED_NEAR_MISS_OTHER):
                by_c[0].append((f"ohs_{prefix}_{ui}", txt))
        return by_c

    tr_by_c = extract_pool(ohs["train"], "87")
    fit_by_c: dict[int, list[tuple[str, str]]] = defaultdict(list)
    dev_by_c: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for c, items in tr_by_c.items():
        perm = rng.permutation(len(items))
        cut = int(round(0.62 * len(items)))
        for idx in perm[:cut]:
            fit_by_c[c].append(items[idx])
        for idx in perm[cut:]:
            dev_by_c[c].append(items[idx])

    te_by_c = extract_pool(ohs["test"], "88_91")
    seen_texts: set[str] = set()
    T = len(tlist)
    return {
        "fit": _sample_balanced(fit_by_c, pspec.fit_per_topic, pspec.fit_other, T, rng, seen_texts),
        "dev": _sample_balanced(dev_by_c, pspec.dev_per_topic, pspec.dev_other, T, rng, seen_texts),
        "test": _sample_balanced(te_by_c, pspec.test_per_topic, pspec.test_other, T, rng, seen_texts),
    }


def load_docs(pool_id: str, split: str) -> tuple[list[str], list[str]]:
    """Label-free document loader."""
    p = DATA_DIR / "docs" / pool_id / f"{split}.jsonl"
    ids, texts = [], []
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"])
            texts.append(r["text"])
    return ids, texts


def load_non_test_labels(pool_id: str, split: str) -> dict:
    """Load fit or dev gold labels ONLY. Explicitly refuses split == 'test'."""
    if split not in ("fit", "dev"):
        raise ValueError(f"load_non_test_labels strictly forbids split={split!r}")
    return json.loads((DATA_DIR / "labels" / pool_id / f"{split}.json").read_text())


def main() -> None:
    ensure_dirs()
    manifest_path = DATA_DIR / "manifest.json"
    if manifest_path.exists():
        print(f"[prepare_data] Already prepared: {manifest_path}")
        return

    builders = {
        "bills_20": build_bills_20,
        "ng20_10": build_ng20_10,
        "ohsumed_6": build_ohsumed_6,
    }
    manifest = {"pools": {}, "num_topics_total": len(TOPICS)}

    for pool_id, fn in builders.items():
        splits = fn()
        tlist = topics_for_pool(pool_id)
        tids = [t.tid for t in tlist]
        doc_dir = DATA_DIR / "docs" / pool_id
        lab_dir = DATA_DIR / "labels" / pool_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)

        # Verify strict disjointness across splits
        all_ids, all_norms = set(), set()
        pool_meta = {"topic_ids": tids, "splits": {}}
        for sp in ("fit", "dev", "test"):
            docs, y = splits[sp]
            for d in docs:
                assert d["id"] not in all_ids, f"Duplicate doc id {d['id']}"
                nt = _norm_text(d["text"])
                assert nt not in all_norms, f"Duplicate doc text in {pool_id}/{sp}"
                all_ids.add(d["id"])
                all_norms.add(nt)

            dpath = doc_dir / f"{sp}.jsonl"
            with open(dpath, "w") as f:
                for d in docs:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")

            lpath = lab_dir / f"{sp}.json"
            lobj = {"pool_id": pool_id, "split": sp, "topic_ids": tids,
                    "doc_ids": [d["id"] for d in docs], "class_idx": y}
            lpath.write_text(json.dumps(lobj, indent=1))

            counts = {
                "Other": int(sum(1 for c in y if c == 0)),
                **{tids[c - 1]: int(sum(1 for v in y if v == c)) for c in range(1, len(tids) + 1)},
            }
            pool_meta["splits"][sp] = {
                "num_docs": len(docs),
                "docs_sha256": sha256_file(dpath),
                "labels_sha256": sha256_file(lpath),
                "counts": counts,
            }
            print(f"[prepare_data] {pool_id}/{sp}: {len(docs)} docs (Other={counts['Other']})")
        manifest["pools"][pool_id] = pool_meta

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"[prepare_data] Wrote {manifest_path} (sha256={sha256_file(manifest_path)})")


if __name__ == "__main__":
    main()
