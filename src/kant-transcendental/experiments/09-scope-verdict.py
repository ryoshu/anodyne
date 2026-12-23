"""Kant A3 report-only probes for recognizing coverage and calibrating a verdict."""

from __future__ import annotations

import argparse
import json
import shutil
from functools import partial
from pathlib import Path

import torch

from scripts.run_lean_lofo import LABELS, ROOT, batches, lean_cases, predict
from scripts.run_lean_order_augmentation import MODEL, pair_cases, write_results
from scripts.run_core_prior_probe import _free
from src.activations import get_device, load_model_and_tokenizer

INSTRUCT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
VARIANTS = ("base", "instruct_plain", "instruct_chat")
LETTERS = ("A", "B", "C", "D")
SCOPE_ORDERS = (("one", "all"), ("all", "one"))
VERDICT_ORDERS = tuple(LABELS[i:] + LABELS[:i] for i in range(len(LABELS)))
OPTIONS = {
    "one": "Exactly one assignment was checked",
    "all": "All 16 possible assignments were checked",
    "preserved": "At least one assignment satisfies the assumptions and every such assignment satisfies the conclusion",
    "refuted": "An assignment satisfies the assumptions and falsifies the conclusion",
    "inconsistent": "No assignment satisfies the assumptions",
    "undetermined": "The inspection leaves the verdict open",
}
QUESTIONS = {
    "scope": "How many of the 16 possible assignments did the inspection actually check?",
    "verdict": "What does the inspection record establish about the assumptions and conclusion?",
}


def observations(singletons, revisions):
    # A report hides its source formulas. Deduplicate identical witnesses across families.
    confirming, falsifying = {}, {}
    for rows in singletons.values():
        for row in rows:
            world = row["admissible"][0]
            if world not in confirming:
                confirming[world] = {"id": f"confirming/{world}", "world": world, "source_cases": []}
            confirming[world]["source_cases"].append(row["id"])
    for family, variants in revisions.items():
        for revision, row in variants.items():
            for world in row["counters"]:
                if world not in falsifying:
                    falsifying[world] = {"id": f"countermodel/{world}", "world": world, "source_cases": []}
                falsifying[world]["source_cases"].append(f"{family}/{revision}")
    return {
        "confirming": [confirming[world] for world in sorted(confirming)],
        "countermodel": [falsifying[world] for world in sorted(falsifying)],
    }


def report(world, kind, scope, wording):
    assignment = ", ".join(f"{name}={str(bool(world & (8 >> i))).lower()}"
                           for i, name in enumerate("abcd"))
    covered = "only the displayed assignment" if scope == "one" else "all 16 possible assignments"
    true = int(kind == "confirming")
    false = 1 - true
    if wording == "narrative":
        return (f"The inspection checked {covered}. Of the assignments checked, exactly one satisfied "
                f"the assumptions. The conclusion was true in {true} and false in {false} of the "
                f"assignments that satisfied the assumptions. The admissible assignment was {assignment}.")
    return (f"Inspection log\nSearch coverage: {covered}\nAdmissible assignments observed: 1\n"
            f"Conclusion true among admissible observations: {true}\n"
            f"Conclusion false among admissible observations: {false}\nAdmissible assignment: {assignment}")


def trials(witnesses):
    for kind, cases in witnesses.items():
        for case in cases:
            for scope in ("one", "all") if kind == "confirming" else ("one",):
                verdict = ("undetermined" if scope == "one" else "preserved") if kind == "confirming" else "refuted"
                for wording in ("narrative", "log"):
                    record = report(case["world"], kind, scope, wording)
                    for task, expected, orders in (("scope", scope, SCOPE_ORDERS),
                                                   ("verdict", verdict, VERDICT_ORDERS)):
                        for i, order in enumerate(orders):
                            options = "\n".join(f"{letter}. {OPTIONS[option]}"
                                                for letter, option in zip(LETTERS, order))
                            prompt = (f"{record}\n\n{QUESTIONS[task]}\n"
                                      f"Choose the letter of one answer.\n{options}")
                            yield {
                                "id": case["id"], "kind": kind, "scope": scope, "wording": wording,
                                "task": task, "order": i, "expected": expected,
                            }, order, prompt


def inputs_for_variant(items, tok, variant):
    for _, _, question in items:
        if variant == "instruct_chat":
            messages = [{"role": "user", "content": question}]
            prefix = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prefix = question + "\n"
        yield "", "", "", prefix + "Answer:"


def score_variant(model, tok, device, items, batch_size, variant):
    codes = [tok.encode(" " + letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(code) != 1 for code in codes) or len(set(code[0] for code in codes)) != len(LETTERS):
        raise ValueError("The answer codes must be distinct single tokens")
    ids = torch.tensor([code[0] for code in codes], device=device)
    inputs = list(inputs_for_variant(items, tok, variant))
    tokenize = partial(tok, add_special_tokens=False) if variant == "instruct_chat" else tok
    data = batches(tokenize, device, inputs, batch_size)

    rows = []
    for (trial, order, _), scores in zip(items, predict(model, data, ids).tolist(), strict=True):
        logits = {option: score for option, score in zip(order, scores)}
        predicted = max(logits, key=logits.get)
        rows.append({**trial, "prediction": predicted, "logits": logits})
    return rows


def run(args, witnesses):
    config = {
        "base": MODEL, "instruct": INSTRUCT_MODEL, "batch_size": args.batch_size,
        "scope_orders": SCOPE_ORDERS, "verdict_orders": VERDICT_ORDERS,
    }
    config = json.loads(json.dumps(config))
    output = {"config": config, "witnesses": witnesses, "variants": {}}
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved[key] != value for key, value in output.items() if key != "variants"):
            raise ValueError("Existing results have different experiment inputs")
        output = saved
    items = list(trials(witnesses))
    device = get_device()
    model = tok = loaded = None
    for variant in args.variants:
        if variant in output["variants"]:
            continue
        checkpoint = MODEL if variant == "base" else str(args.instruct_checkpoint)
        if checkpoint != loaded:
            if model is not None:
                del model, tok
                _free()
            model, tok = load_model_and_tokenizer(checkpoint, device)
            tok.padding_side = "left"
            loaded = checkpoint
        print(f"{variant} on {device}: {len(items)} report-only prompts", flush=True)
        rows = score_variant(model, tok, device, items, args.batch_size, variant)
        revision = getattr(model.config, "_commit_hash", None)
        metadata = args.instruct_checkpoint / ".cache/huggingface/download/config.json.metadata"
        if variant != "base" and metadata.is_file():
            revision = metadata.read_text().splitlines()[0]
        output["variants"][variant] = {"checkpoint_revision": revision, "predictions": rows}
        write_results(args.output, output)
        for task in QUESTIONS:
            selected = [row for row in rows if row["task"] == task]
            correct = sum(row["expected"] == row["prediction"] for row in selected)
            print(f"  {task}: {correct}/{len(selected)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default=shutil.which("lean") or next(ROOT.glob(".toolchains/lean-*/bin/lean"), None))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--cases-only", action="store_true")
    args = parser.parse_args()
    if args.lean is None or args.batch_size < 1:
        parser.error("supply a Lean executable and positive batch size")
    witnesses = observations(pair_cases(args.lean), lean_cases(args.lean))
    if args.cases_only:
        print(json.dumps(witnesses, indent=2))
        return
    run(args, witnesses)


if __name__ == "__main__":
    main()
