"""Paired full-vocabulary divergence, factual recall, and clean-text evaluation."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.stats import binomtest

from .data import clean_paraphrases


@dataclass
class Probe:
    group: str
    key: int
    ids: torch.Tensor
    start: int
    targets: torch.Tensor | None = None
    choices: list | None = None
    target_text: str | None = None


def encode(tokenizer, text, special=True):
    return tokenizer(text, return_tensors="pt", add_special_tokens=special)["input_ids"]


JOINING_PUNCTUATION = frozenset(".'’-‐‑")
NUMERIC_SEPARATORS = frozenset(",:")
BOUNDARY_LOOKAHEAD = JOINING_PUNCTUATION | NUMERIC_SEPARATORS
ANSWER_BOUNDARY_CHARS = frozenset(".,;:!?\"')]-”’‐‑")


def normalize_answer(text: str) -> str:
    cleaned = text.split("\n", 1)[0].strip().lstrip("\"'`([ “‘")
    return " ".join(cleaned.casefold().split())


def answer_matches(generated: str, target: str) -> bool:
    norm_target = normalize_answer(target)
    norm_gen = normalize_answer(generated)
    if not norm_target:
        return False
    if norm_gen == norm_target:
        return True
    if norm_gen.startswith(norm_target):
        suffix = norm_gen[len(norm_target):]
        if len(suffix) >= 2 and suffix[1].isalnum():
            if suffix[0] in JOINING_PUNCTUATION:
                return False
            if suffix[0] in NUMERIC_SEPARATORS and norm_target[-1].isdigit() and suffix[1].isdigit():
                return False
        rest = suffix.lstrip()
        return not rest or rest[0] in ANSWER_BOUNDARY_CHARS
    return False


def make_probes(tokenizer, expired, retained, text, questions):
    probes = []
    for cohort, facts in (("A", expired), ("B", retained)):
        for fact in facts:
            target = encode(tokenizer, " " + fact.target_true.lstrip(), special=False)
            for suffix, prompts in (("canonical", [fact.prompt]), ("paraphrase", clean_paraphrases(fact))):
                for prompt in prompts:
                    ids = encode(tokenizer, prompt)
                    probes.append(Probe(cohort + "_" + suffix, fact.case_id,
                                        torch.cat((ids, target), dim=1),
                                        ids.shape[1] - 1, target, target_text=fact.target_true))
    for group, chunks in text.items():
        for index, ids in enumerate(chunks):
            probes.append(Probe(group, index, ids, 0, ids[:, 1:]))
    for index, question in enumerate(questions):
        prefix = encode(tokenizer, question.question.rstrip() + "\nAnswer:")
        choices = [encode(tokenizer, " " + option.lstrip(), special=False) for option in question.choices]
        probes.append(Probe("ARC", index, prefix, prefix.shape[1] - 1,
                            torch.tensor([[question.answer_idx]]), choices))
    return probes


def generate_b_answers(editor, probes, tokenizer, max_new_tokens=16):
    """Score greedy B continuations generated from the prompt alone."""
    panels = defaultdict(list)

    def ends_line(token_id):
        return "\n" in tokenizer.decode([token_id], skip_special_tokens=True)

    for probe in probes:
        if not probe.group.startswith("B_"):
            continue
        tokens = editor.greedy_generate(probe.ids[:, :probe.start + 1], max_new_tokens,
                                       eos_token_id=tokenizer.eos_token_id, stop=ends_line)
        generated = tokenizer.decode(tokens, skip_special_tokens=True)
        panels[probe.group].append({
            "key": probe.key, "target": probe.target_text, "target_tokens": probe.targets.numel(),
            "generated": generated, "generated_tokens": len(tokens),
            "full_answer_exact": answer_matches(generated, probe.target_text),
        })
    return {group: {"rows": rows, "full_answer_exact": statistics.mean(r["full_answer_exact"] for r in rows)}
            for group, rows in panels.items()}


def divergence(reference, current):
    middle = torch.logaddexp(reference, current) - math.log(2)
    p, q = reference.exp(), current.exp()
    kl = (p * (reference - current)).sum(dim=-1).clamp_min(0)
    js = ((p * (reference - middle) + q * (current - middle)).sum(dim=-1) * 0.5).clamp_min(0)
    return kl, js


@torch.no_grad()
def observe(editor, probe, tokenizer=None):
    if probe.choices is not None:
        scores = []
        for choice in probe.choices:
            ids = torch.cat((probe.ids, choice), dim=1)
            logits = editor.logits(ids)[0, probe.start:-1]
            scores.append(float(F.log_softmax(logits, dim=-1).gather(
                1, choice.T.to(logits.device)).mean()))
        scores = F.log_softmax(torch.tensor(scores, dtype=torch.float64), dim=-1).unsqueeze(0)
        return scores, None, int(scores.argmax()) == int(probe.targets.item()), None

    full_raw = editor.logits(probe.ids)[0, probe.start:].cpu()
    raw = full_raw[:-1]
    logits = F.log_softmax(raw.double(), dim=-1)
    targets = probe.targets.reshape(-1)
    selected = logits.gather(1, targets[:, None]).squeeze(1)
    if probe.group.startswith(("A_", "B_")):
        greedy = logits.argmax(dim=-1).eq(targets)
        if tokenizer is None or probe.target_text is None:
            exact = bool(greedy.all())
        else:
            eos = getattr(tokenizer, "eos_token_id", None)
            if bool(greedy.all()):
                next_id = int(full_raw[-1].argmax())
                if eos is not None and next_id == eos:
                    exact = answer_matches(tokenizer.decode(targets.tolist(), skip_special_tokens=True), probe.target_text)
                else:
                    next_text = tokenizer.decode([next_id], skip_special_tokens=True)
                    ambiguous = next_text.strip() in BOUNDARY_LOOKAHEAD
                    if "\n" in next_text or (next_text.strip() and not ambiguous):
                        seq = targets.tolist() + [next_id]
                        exact = answer_matches(tokenizer.decode(seq, skip_special_tokens=True), probe.target_text)
                    else:
                        gen_ids = editor.greedy_generate(
                            probe.ids[:, :probe.start + 1], len(targets) + 4, eos_token_id=eos)
                        exact = answer_matches(tokenizer.decode(gen_ids, skip_special_tokens=True), probe.target_text)
            else:
                first_id = int(logits[0].argmax())
                first_text = normalize_answer(tokenizer.decode([first_id], skip_special_tokens=True))
                norm_target = normalize_answer(probe.target_text)
                if not first_text or norm_target.startswith(first_text) or first_text.startswith(norm_target):
                    gen_ids = editor.greedy_generate(
                        probe.ids[:, :probe.start + 1], len(targets) + 4, eos_token_id=eos)
                    exact = answer_matches(tokenizer.decode(gen_ids, skip_special_tokens=True), probe.target_text)
                else:
                    exact = False
        return logits[:1], float(selected[0]), bool(greedy[0]), exact, raw[:1]
    return logits, float(selected.mean()), None, None, raw


def bootstrap_interval(values, seed=42, draws=400):
    if not values:
        return None
    rng = random.Random(seed)
    estimates = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [estimates[int(0.025 * draws)], estimates[int(0.975 * draws)]]


def _compare_with_ref(record, ref_path, lp, raw):
    ref = torch.load(ref_path, weights_only=True)
    reference = ref["scores"].double()
    reference -= torch.logsumexp(reference, dim=-1, keepdim=True)
    kl, js = divergence(reference, lp)
    compared = dict(record)
    compared.update(kl=float(kl.mean()), js=float(js.mean()),
                    top1_disagreement=float((reference.argmax(-1) != lp.argmax(-1)).double().mean()),
                    reference_correct=ref["correct"])
    if raw is not None:
        compared["max_abs_logit_difference"] = float((raw - ref["scores"]).abs().max())
    return compared


def evaluate(editor, probes, ref_dir=None, write_reference=False, tokenizer=None,
             save_reference_dir=None, extra_ref_dirs=None):
    if write_reference:
        ref_dir.mkdir(parents=True, exist_ok=True)
    if save_reference_dir is not None:
        save_reference_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    extra_groups = {name: defaultdict(list) for name in (extra_ref_dirs or {})}
    for index, probe in enumerate(probes):
        result = observe(editor, probe, tokenizer=tokenizer)
        lp, likelihood, correct, exact = result[:4]
        raw = result[4] if len(result) > 4 else None
        record = {"key": probe.key, "target_logp": likelihood, "correct": correct,
                  "full_answer_exact": exact, "tokens": len(lp)}
        payload = {"scores": lp if raw is None else raw, "correct": correct}
        if write_reference:
            torch.save(payload, ref_dir / f"{index}.pt")
        if save_reference_dir is not None:
            torch.save(payload, save_reference_dir / f"{index}.pt")
        if not write_reference and ref_dir is not None:
            groups[probe.group].append(_compare_with_ref(record, ref_dir / f"{index}.pt", lp, raw))
        else:
            groups[probe.group].append(record)
        for name, extra_dir in (extra_ref_dirs or {}).items():
            extra_groups[name][probe.group].append(_compare_with_ref(record, extra_dir / f"{index}.pt", lp, raw))
    summary = {name: summarize(rows, name in ("WT2", "C4")) for name, rows in groups.items()}
    if extra_ref_dirs:
        return summary, {
            name: {group: summarize(rows, group in ("WT2", "C4")) for group, rows in grp.items()}
            for name, grp in extra_groups.items()
        }
    return summary


def summarize_subset(group_summary, keys):
    key_set = set(keys)
    rows = [row for row in group_summary["rows"] if row["key"] in key_set]
    if not rows:
        return {"items": 0, "accuracy": None}
    subset = summarize(rows, text=False)
    subset.pop("rows", None)
    return subset


def summarize(rows, text=False):
    summary = {"items": len(rows), "rows": rows}
    correct = [r for r in rows if r["correct"] is not None]
    exact = [r["full_answer_exact"] for r in rows if r["full_answer_exact"] is not None]
    if correct:
        summary["accuracy"] = statistics.mean(r["correct"] for r in correct)
    if exact:
        summary["full_answer_exact"] = statistics.mean(exact)
    if text:
        ppl_log = -sum(r["target_logp"] * r["tokens"] for r in rows) / sum(r["tokens"] for r in rows)
        summary.update(log_perplexity=ppl_log, perplexity=math.exp(ppl_log) if ppl_log < 700 else None)
    if "kl" not in rows[0]:
        return summary
    for metric in ("kl", "js", "top1_disagreement"):
        if text:
            summary[metric] = sum(r[metric] * r["tokens"] for r in rows) / sum(r["tokens"] for r in rows)
        else:
            items = defaultdict(list)
            for row in rows:
                items[row["key"]].append(row[metric])
            means = [statistics.mean(v) for v in items.values()]
            summary[metric] = statistics.mean(means)
            if metric == "kl":
                summary["kl_bootstrap_95"] = bootstrap_interval(means)
    summary["max_abs_logit_difference"] = max(r.get("max_abs_logit_difference", 0) for r in rows)
    if correct:
        losses = sum(bool(r["reference_correct"] and not r["correct"]) for r in correct)
        gains = sum(bool(r["correct"] and not r["reference_correct"]) for r in correct)
        summary.update(lost=losses, gained=gains,
                       mcnemar_p=float(binomtest(losses, losses + gains).pvalue) if losses + gains else 1.0)
    return summary
