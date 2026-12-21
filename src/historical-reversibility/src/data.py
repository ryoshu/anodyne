"""Dataset helpers adapted from Doctor Sleep and matched CounterFact streams."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset


@dataclass
class FactExample:
    case_id: int
    subject: str
    prompt: str
    target_true: str
    relation_id: str
    paraphrase_prompts: list[str]
    neighborhood_prompts: list[str]



@dataclass
class ArcQuestion:
    question: str
    choices: list[str]
    answer_idx: int



def first_target_token_id(tokenizer, target_str: str) -> int:
    """Return the first token ID of `target_str` with a leading space."""
    text = target_str if target_str.startswith(" ") else f" {target_str}"
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(target_str, add_special_tokens=False)
    return int(ids[0])



def find_last_subject_token_idx(tokenizer, prompt: str, subject: str) -> int:
    """Return the token index of the last token belonging to `subject` in `prompt`."""
    char_start = prompt.find(subject)
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    if char_start == -1:
        return len(input_ids) - 1

    char_end = char_start + len(subject)
    last_idx = None
    for idx, (s, e) in enumerate(offsets):
        if e == 0 and s == 0:
            continue
        if s < char_end and e > char_start:
            last_idx = idx

    return last_idx if last_idx is not None else len(input_ids) - 1



def strip_distractor_prefix(prompt: str, subject: str) -> str:
    """Strip CounterFact's random prepended distractor sentence before `subject`."""
    idx = prompt.find(subject)
    if idx <= 0:
        return prompt.strip()
    prefix = prompt[:idx]
    cut = -1
    for sep in (". ", "! ", "? ", "\n"):
        pos = prefix.rfind(sep)
        if pos != -1:
            cut = max(cut, pos + len(sep))
    return prompt[cut:].strip() if cut != -1 else prompt.strip()



def load_counterfact(
    dataset_name: str = "azhx/counterfact",
    split: str = "train",
    max_examples: int | None = None,
    revision: str | None = None,
) -> list[FactExample]:
    """Load CounterFact examples with paraphrases and neighborhood prompts."""
    ds = load_dataset(dataset_name, split=split, revision=revision)
    examples: list[FactExample] = []

    for i, row in enumerate(ds):
        if max_examples is not None and len(examples) >= max_examples:
            break

        if "requested_rewrite" in row and isinstance(row["requested_rewrite"], dict):
            rw = row["requested_rewrite"]
            subject = rw["subject"].strip()
            prompt_template = rw["prompt"]
            prompt = prompt_template.format(subject) if "{}" in prompt_template else prompt_template
            target_true = (
                rw["target_true"]["str"].strip()
                if isinstance(rw["target_true"], dict)
                else str(rw["target_true"]).strip()
            )
            relation_id = rw.get("relation_id", "")
        else:
            subject = str(row["subject"]).strip()
            prompt = str(row["prompt"])
            target_true = str(row["target_true"]).strip()
            relation_id = str(row.get("relation_id", ""))

        if subject not in prompt:
            continue

        paraphrases = [p for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and p.strip()]
        neighborhood = [p for p in row.get("neighborhood_prompts", []) if isinstance(p, str) and p.strip()]

        examples.append(
            FactExample(
                case_id=int(row.get("case_id", i)),
                subject=subject,
                prompt=prompt,
                target_true=target_true,
                relation_id=relation_id,
                paraphrase_prompts=paraphrases,
                neighborhood_prompts=neighborhood,
            )
        )

    return examples



def load_wikitext_chunks(
    tokenizer,
    split: str = "train",
    n_chunks: int = 128,
    seq_len: int = 128,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    revision: str | None = None,
) -> list[torch.Tensor]:
    """Load non-empty WikiText-2 text chunks tokenized to at most `seq_len` tokens."""
    ds = load_dataset(dataset_name, dataset_config, split=split, revision=revision)
    chunks: list[torch.Tensor] = []
    for row in ds:
        text = row["text"].strip()
        if len(text) < 80:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
        if ids.shape[1] >= 16:
            chunks.append(ids)
            if len(chunks) >= n_chunks:
                break
    return chunks



def load_c4_chunks(
    tokenizer,
    n_train: int = 800,
    n_val: int = 64,
    seq_len: int = 128,
    cache_path: Path | None = None,
    revision: str | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Stream held-out C4 English web-text chunks for C4 Sleep and OOD PPL (with optional disk cache)."""
    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if len(cached["train"]) >= n_train and len(cached["val"]) >= n_val:
            return cached["train"][:n_train], cached["val"][:n_val]

    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True, revision=revision)
    all_chunks: list[torch.Tensor] = []
    need = n_train + n_val
    for row in ds:
        text = row["text"].strip()
        if len(text) < 120:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
        if ids.shape[1] >= 32:
            all_chunks.append(ids)
            if len(all_chunks) >= need:
                break

    train_chunks = all_chunks[:n_train]
    val_chunks = all_chunks[n_train : n_train + n_val]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train": train_chunks, "val": val_chunks}, cache_path)

    return train_chunks, val_chunks


def load_c4_splits(
    tokenizer,
    n_val: int = 64,
    n_spectral: int = 0,
    n_sleep: int = 0,
    n_recovery: int = 0,
    seq_len: int = 128,
    revision: str | None = None,
    cache_path: Path | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Reserve evaluation, spectral, and recovery chunks before the variable Sleep pool."""
    need = n_val + n_spectral + n_sleep + n_recovery
    if need == 0:
        return {"val": [], "spectral": [], "sleep": [], "recovery": []}
    if cache_path is not None:
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        all_chunks = (cached["train"] + cached["val"])[:need]
        if any(chunk.ndim != 2 or chunk.shape[0] != 1 or not 32 <= chunk.shape[1] <= seq_len
               or chunk.dtype != torch.long for chunk in all_chunks):
            raise ValueError(f"Invalid token chunks in {cache_path}")
    else:
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True, revision=revision)
        all_chunks = []
        for row in ds:
            text = row["text"].strip()
            if len(text) < 120:
                continue
            ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
            if ids.shape[1] >= 32:
                all_chunks.append(ids)
                if len(all_chunks) >= need:
                    break
    if len(all_chunks) < need:
        raise ValueError(f"C4 stream returned {len(all_chunks)} chunks, needed {need}")
    i0 = n_val
    i1 = i0 + n_spectral
    i2 = i1 + n_recovery
    i3 = i2 + n_sleep
    return {
        "val": all_chunks[:i0],
        "spectral": all_chunks[i0:i1],
        "recovery": all_chunks[i1:i2],
        "sleep": all_chunks[i2:i3],
    }



def load_arc_easy(n_questions: int = 200, seed: int = 42, revision: str | None = None) -> list[ArcQuestion]:
    """Load `n_questions` multiple-choice items from ARC-Easy test split."""
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test", revision=revision)
    items: list[ArcQuestion] = []
    for row in ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans_key = row["answerKey"]
        if ans_key not in labels:
            continue
        items.append(
            ArcQuestion(
                question=row["question"],
                choices=list(texts),
                answer_idx=labels.index(ans_key),
            )
        )
    random.Random(seed).shuffle(items)
    return items[:n_questions]



@dataclass
class Streams:
    expired: list[FactExample]
    disjoint: list[FactExample]
    overlapping: list[FactExample]


def clean_paraphrases(fact: FactExample) -> list[str]:
    return list(dict.fromkeys(
        cleaned for prompt in fact.paraphrase_prompts
        if (cleaned := strip_distractor_prefix(prompt, fact.subject))
        and cleaned != fact.prompt.strip()
    ))


def normalized_subject(fact):
    return " ".join(fact.subject.casefold().split())


def load_gate_stream(path, facts, tokenizer, seed, n_a, n_b, model_revision, *, retained_count=None):
    """Reconstruct the Part 1 stream and optionally extend its retained prefix."""
    design = json.loads(path.read_text())["design"]
    if (design["seed"], design["condition"], design["precision"]) != (seed, "disjoint_fp32", "fp32"):
        raise ValueError(f"{path}: expected the disjoint FP32 result for seed {seed}")
    recorded_revision = design["config"].get("resolved_model_revision")
    if model_revision and recorded_revision and model_revision != recorded_revision:
        raise ValueError(f"{path}: model revision differs from the Part 1 result")

    expired_ids, retained_ids = design["expired_ids"], design["retained_ids"]
    if len(expired_ids) != n_a or len(retained_ids) != n_b:
        raise ValueError(f"{path}: expected {n_a} expired and {n_b} retained IDs")
    ids = expired_ids + retained_ids
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate fact IDs")
    facts_by_id = {fact.case_id: fact for fact in facts}
    missing = set(ids) - facts_by_id.keys()
    if missing:
        raise ValueError(f"{path}: missing CounterFact IDs {sorted(missing)}")
    expired = [facts_by_id[case_id] for case_id in expired_ids]
    retained = [facts_by_id[case_id] for case_id in retained_ids]

    def disjoint_keys(cohort):
        return (
            {normalized_subject(fact) for fact in cohort},
            {fact.relation_id for fact in cohort},
            {first_target_token_id(tokenizer, fact.target_true) for fact in cohort},
        )

    a_keys, b_keys = disjoint_keys(expired), disjoint_keys(retained)
    if any(a & b for a, b in zip(a_keys, b_keys)):
        raise ValueError(f"{path}: the loaded cohorts share subjects, relations, or target tokens")
    if retained_count is None or retained_count <= n_b:
        return Streams(expired, retained if retained_count is None else retained[:retained_count], [])

    a_subjects, a_relations, a_tokens = a_keys
    used_subjects = a_subjects | b_keys[0]
    used_ids = set(ids)
    candidates = sorted(facts_by_id.values(), key=lambda fact: fact.case_id)
    random.Random(seed).shuffle(candidates)
    for fact in candidates:
        subject = normalized_subject(fact)
        if (fact.case_id in used_ids or not subject or subject in used_subjects
                or not fact.relation_id or fact.relation_id in a_relations
                or not fact.target_true or first_target_token_id(tokenizer, fact.target_true) in a_tokens):
            continue
        retained.append(fact)
        used_subjects.add(subject)
        if len(retained) == retained_count:
            return Streams(expired, retained, [])
    raise ValueError(f"{path}: only {len(retained)} eligible retained facts for {retained_count} requested")


def build_streams(facts, tokenizer, n_a, n_b, seed, overlap_fraction=0.25,
                  require_overlap=True, difficulty=None) -> Streams:
    """Match B slots by relation, replacing a subset with target-overlapping facts."""
    rng = random.Random(seed)
    pool = list({fact.case_id: fact for fact in facts
                 if fact.relation_id and fact.subject and fact.target_true}.values())
    rng.shuffle(pool)
    tokens = {fact.case_id: first_target_token_id(tokenizer, fact.target_true) for fact in pool}
    subject = {fact.case_id: normalized_subject(fact) for fact in pool}
    difficulty = difficulty or {}
    needed = max(1, round(n_b * overlap_fraction)) if require_overlap else 0

    def unique_subjects(items, excluded=()):
        seen = set(excluded)
        result = []
        for fact in items:
            key = subject[fact.case_id]
            if key not in seen:
                result.append(fact)
                seen.add(key)
        return result

    relations = list(dict.fromkeys(fact.relation_id for fact in pool))
    for attempt in range(64):
        rng.shuffle(relations)
        allowed = set(relations[:max(1, len(relations) // (3 if attempt % 2 else 5))])
        candidates = (fact for fact in pool if fact.relation_id in allowed and clean_paraphrases(fact))
        expired = unique_subjects(candidates)[:n_a]
        if len(expired) < n_a:
            continue
        a_relations = {fact.relation_id for fact in expired}
        a_subjects = {subject[fact.case_id] for fact in expired}
        a_tokens = {tokens[fact.case_id] for fact in expired}
        eligible = [fact for fact in pool if fact.relation_id not in a_relations
                    and subject[fact.case_id] not in a_subjects]
        disjoint = unique_subjects(fact for fact in eligible if tokens[fact.case_id] not in a_tokens)
        if len(disjoint) < n_b:
            continue
        if not require_overlap:
            return Streams(expired, disjoint[:n_b], [])
        by_relation = {}
        for fact in eligible:
            if tokens[fact.case_id] in a_tokens:
                by_relation.setdefault(fact.relation_id, []).append(fact)
        disjoint.sort(key=lambda fact: fact.relation_id not in by_relation)
        disjoint = disjoint[:n_b]
        used = {subject[fact.case_id] for fact in disjoint}
        pairs = []
        for fact in disjoint:
            options = [candidate for candidate in by_relation.get(fact.relation_id, [])
                       if subject[candidate.case_id] not in used]
            replacement = fact
            if options and needed:
                replacement = min(options, key=lambda candidate: abs(
                    difficulty.get(candidate.case_id, 0) - difficulty.get(fact.case_id, 0)))
                used.add(subject[replacement.case_id])
                needed -= 1
            pairs.append((fact, replacement))
        if needed == 0:
            rng.shuffle(pairs)
            return Streams(expired, [a for a, _ in pairs], [b for _, b in pairs])
        needed = max(1, round(n_b * overlap_fraction))
    raise ValueError("Could not construct matched target-overlap and disjoint cohorts. "
                     "Increase the fact pool or reduce the requested cohort sizes or overlap.")
