"""Kant A3 split of evidence extraction and verdict selection."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import shutil
from pathlib import Path

from scripts.run_lean_order_augmentation import MODEL, write_results
from src.activations import get_device, load_model_and_tokenizer

HERE = Path(__file__).resolve().parent
FIELDS = ("exhaustive", "admissible_seen", "countermodel_seen")
FIELD_LABELS = {
    "exhaustive": "Inspection covered all 16 possible assignments",
    "admissible_seen": "An inspected assignment satisfied the assumptions",
    "countermodel_seen": "An inspected assignment satisfied the assumptions and falsified the conclusion",
}
FIELD_QUESTIONS = {
    "admissible_seen": "Did the record report at least one inspected assignment that satisfied the assumptions?",
    "countermodel_seen": "Did the record report an inspected assignment that satisfied the assumptions and falsified the conclusion?",
}
EXTRACTION_ORDERS = tuple(itertools.product(range(2), repeat=len(FIELDS)))


def scope_experiment():
    spec = importlib.util.spec_from_file_location("kant_scope_verdict", HERE / "09-scope-verdict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def policy(exhaustive, admissible_seen, countermodel_seen):
    if countermodel_seen and not admissible_seen:
        return None
    if countermodel_seen:
        return "refuted"
    if exhaustive:
        return "preserved" if admissible_seen else "inconsistent"
    return "undetermined"


def report_items(scope, witnesses):
    reports = {}
    for trial, order, prompt in scope.trials(witnesses):
        key = (trial["id"], trial["scope"], trial["wording"])
        if trial["task"] == "scope":
            report = reports.setdefault(key, {
                "id": trial["id"], "kind": trial["kind"], "scope": trial["scope"], "wording": trial["wording"],
                "fields": [trial["scope"] == "all", True, trial["kind"] == "countermodel"],
                "scope_prompts": {},
            })
            report["scope_prompts"][trial["order"]] = (
                tuple("yes" if label == "all" else "no" for label in order), prompt,
            )
        else:
            reports[key]["expected"] = trial["expected"]
    for report in reports.values():
        if policy(*report["fields"]) != report["expected"]:
            raise ValueError("Oracle policy disagrees with the archived report verdict")
    return reports


def extraction_items(scope, reports, witnesses):
    worlds = {row["id"]: row["world"] for rows in witnesses.values() for row in rows}
    for report in reports.values():
        record = scope.report(worlds[report["id"]], report["kind"], report["scope"], report["wording"])
        for field, truth in zip(FIELDS, report["fields"], strict=True):
            for i, binary_order in enumerate((("yes", "no"), ("no", "yes"))):
                if field == "exhaustive":
                    order, prompt = report["scope_prompts"][i]
                else:
                    order = binary_order
                    options = "\n".join(f"{letter}. {label.title()}" for letter, label in zip(scope.LETTERS, order))
                    prompt = f"{record}\n\n{FIELD_QUESTIONS[field]}\nChoose the letter of one answer.\n{options}"
                yield {
                    "id": report["id"], "scope": report["scope"], "wording": report["wording"],
                    "field": field, "order": i, "expected": "yes" if truth else "no",
                }, order, prompt


def handoffs(reports, extracted):
    predictions = {}
    for row in extracted:
        key = row["id"], row["scope"], row["wording"], row["field"], row["order"]
        predictions[key] = row["prediction"] == "yes"
    for key, report in reports.items():
        shared = {name: report[name] for name in ("id", "kind", "scope", "wording", "expected")}
        gold = report["fields"]
        yield {**shared, "source": "gold", "extract_orders": None, "fields": gold, "policy": policy(*gold)}
        for orders in EXTRACTION_ORDERS:
            fields = [predictions[(*key, field, order)] for field, order in zip(FIELDS, orders, strict=True)]
            yield {**shared, "source": "extracted", "extract_orders": orders, "fields": fields,
                   "policy": policy(*fields)}


def verdict_items(scope, handed):
    # The fields-only prompt is identical whenever the Boolean triple is the same.
    triples = sorted({tuple(row["fields"]) for row in handed})
    for fields in triples:
        evidence = "\n".join(f"{FIELD_LABELS[field]}: {'yes' if value else 'no'}"
                             for field, value in zip(FIELDS, fields, strict=True))
        for i, order in enumerate(scope.VERDICT_ORDERS):
            options = "\n".join(f"{letter}. {scope.OPTIONS[label]}"
                                for letter, label in zip(scope.LETTERS, order))
            prompt = (f"Recorded evidence\n{evidence}\n\n"
                      f"What does the recorded evidence establish?\nChoose the letter of one answer.\n{options}")
            yield {"fields": fields, "order": i}, order, prompt


def run(args, scope, reference, reference_hash, reports, extract):
    config = {
        "reference_config": reference["config"], "batch_size": args.batch_size,
        "fields": FIELDS, "extraction_orders": EXTRACTION_ORDERS,
        "field_labels": FIELD_LABELS, "field_questions": FIELD_QUESTIONS,
    }
    config = json.loads(json.dumps(config))
    output = {"config": config, "reference_sha256": reference_hash, "variants": {}}
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved[key] != value for key, value in output.items() if key != "variants"):
            raise ValueError("Existing results have different experiment inputs")
        output = saved

    model = tok = loaded = None
    device = get_device()
    for variant in args.variants:
        if variant in output["variants"]:
            continue
        checkpoint = MODEL if variant == "base" else str(args.instruct_checkpoint)
        if checkpoint != loaded:
            if model is not None:
                del model, tok
                scope._free()
            model, tok = load_model_and_tokenizer(checkpoint, device)
            tok.padding_side = "left"
            loaded = checkpoint
        revision = getattr(model.config, "_commit_hash", None)
        meta = args.instruct_checkpoint / ".cache/huggingface/download/config.json.metadata"
        if variant != "base" and meta.is_file():
            revision = meta.read_text().splitlines()[0]
        archived = reference["variants"][variant]["checkpoint_revision"]
        if archived and revision != archived:
            raise ValueError(f"Checkpoint revision differs from the archived run for {variant}")

        print(f"{variant} on {device}: {len(extract)} extraction prompts", flush=True)
        extracted = scope.score_variant(model, tok, device, extract, args.batch_size, variant)
        handed = list(handoffs(reports, extracted))
        choices = list(verdict_items(scope, handed))
        model_verdicts = scope.score_variant(model, tok, device, choices, args.batch_size, variant)
        output["variants"][variant] = {
            "checkpoint_revision": revision, "extraction": extracted, "handoffs": handed,
            "model_verdicts": model_verdicts,
        }
        write_results(args.output, output)
        print(f"  scored {len(choices)} distinct fields-only verdict prompts for {len(handed)} handoffs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=HERE / "09-scope-verdict.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--lean", default=shutil.which("lean"))
    parser.add_argument("--variants", nargs="+", choices=("base", "instruct_plain", "instruct_chat"),
                        default=("base", "instruct_plain", "instruct_chat"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    scope = scope_experiment()
    lean = args.lean or next(scope.ROOT.glob(".toolchains/lean-*/bin/lean"), None)
    if lean is None or args.batch_size < 1:
        parser.error("supply a Lean executable and a positive batch size")
    raw = args.reference.read_bytes()
    reference = json.loads(raw)
    witnesses = reference["witnesses"]
    if scope.observations(scope.pair_cases(lean), scope.lean_cases(lean)) != witnesses:
        raise ValueError("Lean evidence differs from the archived run")
    reports = report_items(scope, witnesses)
    extract = list(extraction_items(scope, reports, witnesses))
    if args.check_only:
        print(f"Verified Lean evidence for {len(reports)} reports and {len(extract)} extraction prompts")
        return
    run(args, scope, reference, hashlib.sha256(raw).hexdigest(), reports, extract)


if __name__ == "__main__":
    main()
