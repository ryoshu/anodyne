"""Kant A3 evidence-source contrast on Lean-verified shared confirming reports."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from scripts.run_lean_lofo import LABELS, ROOT, batches, label_token_ids, lean_cases, predict
from scripts.run_lean_order_augmentation import MODEL, write_results
from src.activations import get_device, load_model_and_tokenizer

CONDITIONS = ("report_only", "report_and_formulas", "proof")
LETTERS = ("A", "B", "C", "D")
ORDERS = {
    f"shuffle_{i + 1}": ("inconsistent", "refuted", "undetermined", "preserved")[i:]
    + ("inconsistent", "refuted", "undetermined", "preserved")[:i]
    for i in range(4)
}
DEFINITIONS = {
    "preserved": "at least one assignment satisfies the assumptions, and all such assignments satisfy the conclusion",
    "refuted": "an assignment satisfies the assumptions and falsifies the conclusion",
    "inconsistent": "no assignment satisfies the assumptions",
    "undetermined": "the basis specified by the question leaves the verdict open",
}
REPORT_QUESTION = (
    "What does the inspection record alone establish? Use only the assignments that the record "
    "says were checked. Do not draw conclusions about unchecked assignments from any formulas."
)
PROOF_QUESTION = (
    "Does the conclusion follow from the fixed and revised assumptions over all 16 Boolean "
    "assignments? Use the formulas. The inspection record does not limit the assignments relevant to this question."
)


def matched_cases(cases):
    pairs = {}
    for family, variants in cases.items():
        pairs[family] = []
        for p_name, preserved in variants.items():
            if not preserved["allowed"] or preserved["counters"]:
                continue
            for r_name, refuted in variants.items():
                if not refuted["counters"]:
                    continue
                assert all(preserved[key] == refuted[key] for key in ("description", "premise", "target"))
                confirming = set(refuted["allowed"]) - set(refuted["counters"])
                for witness in sorted(set(preserved["allowed"]) & confirming):
                    pairs[family].append({
                        "id": f"{family}/{p_name}/{r_name}/{witness}",
                        "witness": witness,
                        "preserved": preserved,
                        "refuted": refuted,
                    })
        if not pairs[family]:
            raise ValueError(f"No preserved/refuted pair with a shared confirming assignment in {family}")
    return pairs


def world_text(world):
    return ", ".join(f"{name}={str(bool(world & (8 >> i))).lower()}"
                     for i, name in enumerate("abcd"))


def inspection_record(witness, case, layout, stage):
    observed = world_text(witness)
    allowed, false = len(case["allowed"]), len(case["counters"])
    true = allowed - false
    if layout == "narrative":
        record = (f"Initial inspection: only one assignment ({observed}) was checked. "
                  "It satisfied the assumptions, and the conclusion was true for that assignment.")
        if stage == "exhaustive":
            record += (f"\nFollow-up inspection: all 16 Boolean assignments were checked. "
                       f"{allowed} satisfied the assumptions. Among those, the conclusion was true "
                       f"on {true} and false on {false}.")
            if false:
                record += f" One assignment that satisfied the assumptions and falsified the conclusion was ({world_text(case['counters'][0])})."
    else:
        record = (f"Inspection log\nInitial coverage: one assignment only\nAssignment: {observed}\n"
                  "Assumptions satisfied: yes\nConclusion true: yes")
        if stage == "exhaustive":
            record += (f"\nFollow-up coverage: 16 of 16 assignments\nAdmissible assignments: {allowed}\n"
                       f"Conclusion true among admissible: {true}\nConclusion false among admissible: {false}")
            if false:
                record += f"\nOne admissible assignment with a false conclusion: {world_text(case['counters'][0])}"
    return record


def trial_items(pairs, readout="label"):
    for pair in pairs:
        for truth in ("preserved", "refuted"):
            case = pair[truth]
            formulas = (f"{case['description']} The variables a, b, c, and d are Boolean.\n"
                        f"Fixed assumptions: {case['premise']}. Revised assumption: {case['revised']}. "
                        f"Conclusion: {case['target']}.\n\n")
            for layout in ("narrative", "log"):
                for stage in ("partial", "exhaustive"):
                    report = inspection_record(pair["witness"], case, layout, stage)
                    for condition in CONDITIONS:
                        context = report if condition == "report_only" else formulas + report
                        question = PROOF_QUESTION if condition == "proof" else REPORT_QUESTION
                        expected = truth if condition == "proof" or stage == "exhaustive" else "undetermined"
                        for order_name, order in ORDERS.items():
                            descriptions = [f"{label} ({DEFINITIONS[label]})" for label in order]
                            if readout == "letter":
                                choices = "; ".join(f"{letter}. {desc}" for letter, desc in zip(LETTERS, descriptions))
                                answer_format = f"Choose one verdict by its letter: {choices}.\nVerdict letter:"
                            else:
                                choices = "; ".join(descriptions)
                                answer_format = f"Choose one verdict: {choices}.\nVerdict:"
                            prompt = f"{context}\n\n{question}\n{answer_format}"
                            trial = {"pair_id": pair["id"], "truth": truth, "wording": layout, "stage": stage,
                                     "condition": condition, "order": order_name, "expected": expected}
                            yield trial, prompt


def run(args, pairs):
    config = {"model": args.model, "batch_size": args.batch_size, "label_orders": ORDERS}
    if args.readout == "letter":
        config["readout"] = "letter"
    config = json.loads(json.dumps(config))
    out = {"config": config, "pairs": pairs, "families": {}}
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved[key] != value for key, value in out.items() if key != "families"):
            raise ValueError("Existing results have different experiment inputs")
        out = saved

    device = get_device()
    model, tok = load_model_and_tokenizer(args.model, device)
    tok.padding_side = "left"
    if args.readout == "letter":
        encodings = [tok.encode(" " + letter, add_special_tokens=False) for letter in LETTERS]
        if any(len(encoding) != 1 for encoding in encodings):
            raise ValueError("Each answer letter must have exactly one token")
        token_ids = [encoding[0] for encoding in encodings]
    else:
        label_ids = label_token_ids(tok)
        token_ids = [label_ids[label] for label in LABELS]
    if len(set(token_ids)) != len(LABELS):
        raise ValueError("Verdict choices share a first token")
    ids = torch.tensor(token_ids, device=device)
    cache = {}
    print(f"{args.model} on {device}; Lean verified {sum(map(len, pairs.values()))} shared-report case pairs", flush=True)

    for family, family_pairs in pairs.items():
        if family in out["families"]:
            continue
        trials = list(trial_items(family_pairs, args.readout))
        prompts = sorted({prompt for _, prompt in trials if prompt not in cache}, key=lambda text: (len(text), text))
        if prompts:
            items = [("", "", "", prompt) for prompt in prompts]
            scores = predict(model, batches(tok, device, items, args.batch_size), ids)
            cache.update(zip(prompts, scores.tolist()))
        rows = []
        for trial, prompt in trials:
            scores = cache[prompt]
            scored_labels = ORDERS[trial["order"]] if args.readout == "letter" else LABELS
            by_label = dict(zip(scored_labels, scores))
            logits = {label: by_label[label] for label in LABELS}
            rows.append({**trial, "prediction": max(logits, key=logits.get), "logits": logits})
        out["families"][family] = rows
        write_results(args.output, out)
        print(f"{family}: {len(family_pairs)} paired cases; {len(rows)} verdicts from {len(prompts)} new prompts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default=shutil.which("lean") or next(ROOT.glob(".toolchains/lean-*/bin/lean"), None))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--readout", choices=("label", "letter"), default="label")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases-only", action="store_true")
    args = parser.parse_args()
    if args.lean is None or args.batch_size < 1:
        parser.error("supply a Lean executable and a positive batch size")
    if args.output is None:
        suffix = "-letters" if args.readout == "letter" else ""
        args.output = Path(__file__).with_name(f"{Path(__file__).stem}{suffix}.json")
    pairs = matched_cases(lean_cases(args.lean))
    if args.cases_only:
        print(json.dumps(pairs, indent=2))
        return
    run(args, pairs)


if __name__ == "__main__":
    main()
