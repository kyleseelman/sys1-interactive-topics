"""Propose shared System-1 predicate + ordinal score rubric banks strictly from unlabeled `fit` docs.

Uses Qwen/Qwen2.5-14B-Instruct via vLLM (under gpu_lock, exiting immediately so VRAM returns to 0 MiB).
Inputs: ONLY coarse codebook topic titles/descriptions + unlabeled `fit` snippets retrieved by
zero-shot hybrid search. ZERO access to fit/dev/test gold labels!

Structure of each pool's shared System-1 bank:
  1. `seed_noul` (T items, 1 per topic): deterministic zero-shot codebook inclusion question.
  2. `macro_noul` (G items, 1 per macro-group): shared domain/cluster `noul` predicate used by all
     sibling topics in that macro-group.
  3. `shared_score` (6-8 items per pool): 4-level ordinal `score` rubrics (`unrelated`, `incidental`,
     `substantial`, `primary focus`) proposed from unlabeled `fit` snippets and shared across topics.
     Each topic initially attaches to its `seed_noul`, its `macro_noul`, and its top-2 matched
     `shared_score` rubrics (matched by BGE query cosine similarity — zero labels!).
  4. `cand_contrastive_noul` (3*T items): 3 LLM-proposed fine-grained binary `noul` candidates per topic
     (specific mechanism/scope, sibling-boundary exclusion, secondary distinguishing facet).
  5. `cand_paraphrase_noul` (G + min(T, 8) items): LLM-proposed alternative phrasings of initial/macro
     predicates (realistic correlated candidates in the pool to test CMI vs Marginal MI!).
"""

from __future__ import annotations

import json
import re
import time

import numpy as np

from .paths import CACHE_DIR, STAGE_DIR, ensure_dirs, gpu_lock, hf_lock
from .prepare_data import load_docs
from .tasks import POOLS, topics_for_pool

PROPOSER_MODEL = "Qwen/Qwen2.5-14B-Instruct"
SCORE_LEVELS = [
    "Unrelated or absent from the text",
    "Brief or tangential mention only",
    "Substantial secondary component of the text",
    "Central primary focus of the text",
]


def _extract_json(txt: str) -> dict | None:
    txt = txt.strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _clean_q(q: str, fallback: str) -> str:
    q = re.sub(r"\s+", " ", (q or "").strip())
    if len(q) < 15 or len(q) > 280:
        return fallback
    if not q.endswith("?"):
        q = q.rstrip(".") + "?"
    return q


def main() -> None:
    ensure_dirs()
    out_path = STAGE_DIR / "predicate_banks.json"
    if out_path.exists():
        print(f"[propose_predicates] Already exists: {out_path}")
        return

    from huggingface_hub import snapshot_download
    with hf_lock():
        model_dir = snapshot_download(PROPOSER_MODEL, local_files_only=True)

    # Prepare prompts on CPU before acquiring GPU lock
    pool_prompts = []
    topic_prompts = []
    fit_snippets_by_topic: dict[str, list[str]] = {}

    for pid, pspec in POOLS.items():
        _, fit_texts = load_docs(pid, "fit")
        eb = np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz")
        fit_dense, q_dense, fit_bm25 = eb["fit_dense"], eb["query_dense"], eb["fit_bm25_q"]
        tlist = topics_for_pool(pid)

        # Sample 16 diverse unlabeled fit snippets for pool-level rubric proposal
        rng = np.random.default_rng(100 + len(pid))
        sample_idx = rng.choice(len(fit_texts), size=min(16, len(fit_texts)), replace=False)
        pool_snips = "\n".join(f"- {' '.join(fit_texts[i].split()[:45])}" for i in sample_idx)
        t_names = ", ".join(f"{t.title} ({t.macro_group})" for t in tlist)
        n_rubrics = 6

        pool_prompts.append((
            pid,
            n_rubrics,
            (
                f"You are designing {n_rubrics} reusable cross-cutting topical/analytical rubrics for a corpus of "
                f"{pspec.corpus_name}.\nCodebook topics in this corpus: {t_names}.\n"
                f"Unlabeled corpus snippets:\n{pool_snips}\n\n"
                f"Return STRICT JSON ONLY of the form:\n"
                f'{{"rubrics": ["How central is <cross-cutting theme/mechanism 1> to this document?", ...]}}\n'
                f"with exactly {n_rubrics} clear, distinct, domain-relevant rubric questions."
            ),
        ))

        for ti, t in enumerate(tlist):
            cos_s = fit_dense @ q_dense[ti]
            hyb = 0.5 * (cos_s - cos_s.mean()) / (cos_s.std() + 1e-8) + 0.5 * (
                fit_bm25[:, ti] - fit_bm25[:, ti].mean()
            ) / (fit_bm25[:, ti].std() + 1e-8)
            top10 = np.argsort(-hyb)[:10]
            snips = "\n".join(f"- {' '.join(fit_texts[i].split()[:50])}" for i in top10)
            fit_snippets_by_topic[t.tid] = [fit_texts[i] for i in top10]

            siblings = [
                f"{s.title} ({s.seed_desc})" for s in tlist if s.tid != t.tid and s.macro_group == t.macro_group
            ]
            other_topics = [s.title for s in tlist if s.macro_group != t.macro_group][:8]
            sib_str = "; ".join(siblings) if siblings else ", ".join(other_topics)

            topic_prompts.append((
                pid,
                t,
                (
                    f"You are designing crisp yes/no diagnostic questions (`noul` predicates) for interactive "
                    f"multi-topic text classification on {pspec.corpus_name}.\n"
                    f"Target topic: {t.title} — {t.seed_desc}\n"
                    f"Competing sibling topics in the same cluster: {sib_str}\n"
                    f"Other topics in the codebook: {', '.join(other_topics)}\n"
                    f"Unlabeled candidate snippets near this topic:\n{snips}\n\n"
                    f"Propose 4 concise yes/no questions (each 12-30 words, ending in '?'):\n"
                    f"1. `specific_inclusion`: tests a concrete core mechanism, subject, or scope required for '{t.title}'.\n"
                    f"2. `sibling_exclusion`: tests whether the document is actually primarily about one of the competing sibling topics ({sib_str}) rather than '{t.title}'.\n"
                    f"3. `distinguishing_constraint`: tests a secondary fine-grained boundary or domain detail separating true '{t.title}' documents from near-misses.\n"
                    f"4. `paraphrase`: a close alternative phrasing of whether the document is primarily about '{t.title}'.\n\n"
                    f"Return STRICT JSON ONLY:\n"
                    f'{{"specific_inclusion": "...", "sibling_exclusion": "...", "distinguishing_constraint": "...", "paraphrase": "..."}}'
                ),
            ))

    # Run vLLM once under gpu_lock and release VRAM immediately
    with gpu_lock():
        t0 = time.perf_counter()
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        llm = LLM(
            model=model_dir,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.75,
            max_model_len=4096,
            enforce_eager=True,
        )
        sp = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=450, seed=20261117)

        all_chat_prompts = []
        for _, _, ptxt in pool_prompts:
            all_chat_prompts.append(
                tok.apply_chat_template(
                    [{"role": "system", "content": "Output valid JSON only."}, {"role": "user", "content": ptxt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        for _, _, ptxt in topic_prompts:
            all_chat_prompts.append(
                tok.apply_chat_template(
                    [{"role": "system", "content": "Output valid JSON only."}, {"role": "user", "content": ptxt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        outputs = llm.generate(all_chat_prompts, sp)
        raw_texts_out = [o.outputs[0].text for o in outputs]
        proposer_sec = time.perf_counter() - t0
        del llm
        torch.cuda.empty_cache()
        print(f"[propose_predicates] Generated {len(raw_texts_out)} predicate proposals in {proposer_sec:.1f}s")

    # Assemble validated predicate banks and match each topic to top-2 shared_score rubrics via BGE (zero labels!)
    pool_raw = raw_texts_out[: len(pool_prompts)]
    topic_raw = raw_texts_out[len(pool_prompts) :]

    # Embed shared rubric texts with BGE-large on CPU/GPU quickly to pick top-2 shared rubrics per topic cleanly
    banks: dict[str, dict] = {"proposer_model": PROPOSER_MODEL, "proposer_gpu_seconds": proposer_sec, "pools": {}}

    topic_cursor = 0
    for pi, (pid, n_rubrics, _) in enumerate(pool_prompts):
        pspec = POOLS[pid]
        tlist = topics_for_pool(pid)
        parsed_pool = _extract_json(pool_raw[pi]) or {}
        rubric_list = parsed_pool.get("rubrics", [])
        if not isinstance(rubric_list, list):
            rubric_list = []

        items: list[dict] = []
        # 1. Seed noul per topic (indices 0 .. T-1)
        for t in tlist:
            items.append({
                "qid": f"{t.tid}__seed",
                "qtype": "noul",
                "role": "seed_noul",
                "owner_topic": t.tid,
                "macro_group": t.macro_group,
                "instructions": f"Does this document primarily belong to the topic '{t.title}' ({t.seed_desc})?",
                "criteria": {
                    "true": f"Yes, the document primarily addresses {t.title}.",
                    "false": f"No, the document does not primarily address {t.title}.",
                },
            })

        # 2. Shared macro-group noul predicates
        macro_qids: dict[str, str] = {}
        for mg in pspec.macro_groups:
            qid = f"{pid}__macro_{re.sub(r'[^a-z0-9]+', '_', mg.lower())}"
            macro_qids[mg] = qid
            mg_topics = ", ".join(t.title for t in tlist if t.macro_group == mg)
            items.append({
                "qid": qid,
                "qtype": "noul",
                "role": "macro_noul",
                "owner_topic": None,
                "macro_group": mg,
                "instructions": f"Does this document fall within the broad domain of {mg} (covering areas such as {mg_topics})?",
                "criteria": {
                    "true": f"Yes, the document belongs to the broad {mg} domain.",
                    "false": f"No, it belongs to a different domain.",
                },
            })

        # 3. Shared 4-level ordinal score rubrics
        score_qids: list[str] = []
        score_texts: list[str] = []
        for ri in range(n_rubrics):
            fb = f"How central is {pspec.macro_groups[ri % len(pspec.macro_groups)]} policy, methodology, or technical mechanism #{ri + 1} to this document?"
            raw_r = rubric_list[ri] if ri < len(rubric_list) and isinstance(rubric_list[ri], str) else fb
            q_inst = _clean_q(raw_r, fb)
            qid = f"{pid}__score_{ri}"
            score_qids.append(qid)
            score_texts.append(q_inst)
            items.append({
                "qid": qid,
                "qtype": "score",
                "role": "shared_score",
                "owner_topic": None,
                "macro_group": None,
                "instructions": q_inst,
                "criteria": SCORE_LEVELS,
            })

        # 4. Candidate contrastive/exclusion + paraphrase noul predicates per topic
        for ti, t in enumerate(tlist):
            _, t_check, _ = topic_prompts[topic_cursor]
            assert t_check.tid == t.tid
            parsed_t = _extract_json(topic_raw[topic_cursor]) or {}
            topic_cursor += 1

            sibs = [s.title for s in tlist if s.tid != t.tid and s.macro_group == t.macro_group]
            sib_label = " or ".join(sibs[:2]) if sibs else "a different topic"

            q_inc = _clean_q(
                str(parsed_t.get("specific_inclusion", "")),
                f"Does this document directly address core mechanisms and specific subject matter of {t.title}?",
            )
            q_exc = _clean_q(
                str(parsed_t.get("sibling_exclusion", "")),
                f"Is this document primarily focused on {sib_label} rather than {t.title}?",
            )
            q_con = _clean_q(
                str(parsed_t.get("distinguishing_constraint", "")),
                f"Does the primary objective of this document specifically target {t.title} as opposed to tangential mentions?",
            )
            q_par = _clean_q(
                str(parsed_t.get("paraphrase", "")),
                f"Would an expert classify the main subject of this text under {t.title}?",
            )

            cand_specs = [
                ("cand_inclusion", q_inc),
                ("cand_exclusion", q_exc),
            ]
            if pid != "bills_20":
                cand_specs.append(("cand_constraint", q_con))
            for role_sub, qtxt in cand_specs:
                items.append({
                    "qid": f"{t.tid}__{role_sub}",
                    "qtype": "noul",
                    "role": role_sub,
                    "owner_topic": t.tid,
                    "macro_group": t.macro_group,
                    "instructions": qtxt,
                    "criteria": {
                        "true": "Yes, this criterion holds for the document.",
                        "false": "No, this criterion does not hold for the document.",
                    },
                })
            # Include realistic correlated paraphrases for topics across macro groups to test CMI vs Marginal MI
            if ti % 2 == 0:
                items.append({
                    "qid": f"{t.tid}__paraphrase",
                    "qtype": "noul",
                    "role": "cand_paraphrase",
                    "owner_topic": t.tid,
                    "macro_group": t.macro_group,
                    "instructions": q_par,
                    "criteria": {
                        "true": f"Yes, it is mainly about {t.title}.",
                        "false": f"No, it is not mainly about {t.title}.",
                    },
                })

        # Assign top-2 shared_score rubrics per topic deterministically using lexical overlap + round-robin diversity
        # (or BGE embeddings) — let's use BGE query cosine similarity!
        from .embed_bm25 import compute_bge_embeddings, BGE_QUERY_PREFIX
        rub_emb = compute_bge_embeddings({f"{pid}_rub": [BGE_QUERY_PREFIX + s for s in score_texts]})[f"{pid}_rub"]
        q_emb = np.load(CACHE_DIR / "embed_bm25" / f"{pid}.npz")["query_dense"]
        sim = q_emb @ rub_emb.T  # [T, n_rubrics]

        qid_to_idx = {it["qid"]: idx for idx, it in enumerate(items)}
        initial_active: dict[str, list[int]] = {}
        candidate_pools: dict[str, list[int]] = {}

        for ti, t in enumerate(tlist):
            top2_r = np.argsort(-sim[ti])[:2].tolist()
            init_qids = [
                f"{t.tid}__seed",
                macro_qids[t.macro_group],
                score_qids[top2_r[0]],
                score_qids[top2_r[1]],
            ]
            init_set = [qid_to_idx[q] for q in init_qids]
            initial_active[t.tid] = init_set

            # Candidate birth pool for topic t: its own 3 contrastive/exclusion predicates, its sibling macro-group's
            # contrastive/exclusion predicates + paraphrases + remaining shared score rubrics!
            cands = []
            for idx, it in enumerate(items):
                if idx in init_set:
                    continue
                if it["role"] == "seed_noul":
                    # Sibling seed predicates can also serve as negative contrast features inside the same macro group!
                    if it["macro_group"] == t.macro_group:
                        cands.append(idx)
                elif it["macro_group"] in (t.macro_group, None):
                    cands.append(idx)
            candidate_pools[t.tid] = sorted(set(cands))

        banks["pools"][pid] = {
            "num_items": len(items),
            "items": items,
            "initial_active": initial_active,
            "candidate_pools": candidate_pools,
        }
        print(
            f"[propose_predicates] {pid}: {len(items)} shared System-1 items "
            f"(cand pool/topic ~ {np.mean([len(v) for v in candidate_pools.values()]):.1f})"
        )

    out_path.write_text(json.dumps(banks, indent=1, sort_keys=True))
    print(f"[propose_predicates] Wrote {out_path}")


if __name__ == "__main__":
    main()
