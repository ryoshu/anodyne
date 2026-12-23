"""Kant A3 factorial test of a verified scope cue and an explicit verdict rule."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from scripts.run_lean_order_augmentation import MODEL, write_results
from src.activations import get_device, load_model_and_tokenizer

HERE = Path(__file__).resolve().parent
CONDITIONS = ("direct", "scope", "rule", "scope_and_rule")
SCOPES = {
    "one": "Verified scope: only one assignment was checked.",
    "all": "Verified scope: all 16 possible assignments were checked.",
}
RULES = {
    "preserved": ("Choose preserved when the inspection covered every assignment, found at least one "
                  "that satisfies the assumptions, and found no such assignment with a false conclusion."),
    "refuted": ("Choose refuted when an inspected assignment satisfies the assumptions and falsifies "
                "the conclusion, even if other assignments were unchecked."),
    "inconsistent": "Choose inconsistent when the inspection covered every assignment and none satisfied the assumptions.",
    "undetermined": ("Choose undetermined when the inspection was partial and found no admissible "
                     "countermodel. A single confirming assignment leaves this verdict open."),
}


def scope_experiment():
    path = HERE / "09-scope-verdict.py"
    spec = importlib.util.spec_from_file_location("kant_a3_scope_verdict", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prompts(experiment, witnesses, condition):
    question_marker = "\n\n" + experiment.QUESTIONS["verdict"]
    for trial, order, prompt in experiment.trials(witnesses):
        if trial["task"] != "verdict":
            continue
        if condition != "direct":
            report, question = prompt.split(question_marker, 1)
            blocks = [report]
            if condition in ("scope", "scope_and_rule"):
                blocks.append(SCOPES[trial["scope"]])
            if condition in ("rule", "scope_and_rule"):
                rules = "\n".join(RULES[label] for label in order)
                blocks.append(f"Decision rule:\n{rules}")
            prompt = "\n\n".join(blocks) + question_marker + question
        yield trial, order, prompt


def run(args, experiment, reference, reference_hash, materials):
    config = {
        "reference_config": reference["config"], "batch_size": args.batch_size, "conditions": CONDITIONS,
        "scope_cues": SCOPES, "rules": RULES,
    }
    config = json.loads(json.dumps(config))
    output = {"config": config, "reference_sha256": reference_hash, "variants": {}}
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved[key] != value for key, value in output.items() if key != "variants"):
            raise ValueError("Existing results have different experiment inputs")
        output = saved

    device = get_device()
    model = tok = loaded = None
    for variant in args.variants:
        checkpoint = MODEL if variant == "base" else str(args.instruct_checkpoint)
        archived = reference["variants"][variant]
        prior = [row for row in archived["predictions"] if row["task"] == "verdict"]
        results = output["variants"].setdefault(variant, {"conditions": {}})
        if len(results["conditions"]) == len(CONDITIONS):
            continue
        if checkpoint != loaded:
            if model is not None:
                del model, tok
                experiment._free()
            model, tok = load_model_and_tokenizer(checkpoint, device)
            tok.padding_side = "left"
            loaded = checkpoint
        revision = getattr(model.config, "_commit_hash", None)
        metadata = args.instruct_checkpoint / ".cache/huggingface/download/config.json.metadata"
        if variant != "base" and metadata.is_file():
            revision = metadata.read_text().splitlines()[0]
        if archived["checkpoint_revision"] and revision != archived["checkpoint_revision"]:
            raise ValueError(f"Checkpoint revision differs from the original run for {variant}")
        results["checkpoint_revision"] = revision

        for condition, items in materials.items():
            if condition in results["conditions"]:
                continue
            rows = experiment.score_variant(model, tok, device, items, args.batch_size, variant)
            record = {"predictions": rows}
            if condition == "direct":
                record["agreement_with_original_verdicts"] = sum(
                    new["prediction"] == old["prediction"] for new, old in zip(rows, prior, strict=True)
                )
            results["conditions"][condition] = record
            write_results(args.output, output)
            pieces = []
            for kind, scope in (("confirming", "one"), ("confirming", "all"), ("countermodel", "one")):
                relevant = [row for row in rows if row["kind"] == kind and row["scope"] == scope]
                correct = sum(row["prediction"] == row["expected"] for row in relevant)
                pieces.append(f"{kind}/{scope} {correct}/{len(relevant)}")
            print(f"{variant} {condition}: {'; '.join(pieces)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=HERE / "09-scope-verdict.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--variants", nargs="+", choices=("base", "instruct_plain", "instruct_chat"),
                        default=("base", "instruct_plain", "instruct_chat"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("supply a positive batch size")
    experiment = scope_experiment()
    raw = args.reference.read_bytes()
    reference = json.loads(raw)
    materials = {condition: list(prompts(experiment, reference["witnesses"], condition)) for condition in CONDITIONS}

    expected = [row for row in reference["variants"]["base"]["predictions"] if row["task"] == "verdict"]
    identity = lambda row: {key: val for key, val in row.items() if key not in ("prediction", "logits")}
    for condition, items in materials.items():
        if [row for row, _, _ in items] != list(map(identity, expected)):
            raise ValueError(f"Report identities changed from the original run for {condition}")
    if args.check_only:
        print(f"Verified identical verdict identities across {len(materials)} conditions of {len(expected)} prompts")
        return
    run(args, experiment, reference, hashlib.sha256(raw).hexdigest(), materials)


if __name__ == "__main__":
    main()
