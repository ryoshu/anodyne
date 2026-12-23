"""Train Qwen on matched Lean coverage reports at the prior control layers."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from scripts.run_lean_lofo import (
    LABELS, REPORTS, ROOT, batches, label_token_ids, lean_cases, predict, train,
)
from scripts.run_lean_order_augmentation import (
    FULL_SCOPE, MODEL, SHORT_SCOPE, evaluation_items, pair_cases, paired_counts,
    score_rows, training_items, write_results,
)
from src.activations import get_device, load_model_and_tokenizer

LAYOUTS = ("train_a", "train_b")
QUESTION = "\nUse only the reported evidence to choose a verdict: "


def paired_prompt(pair, label, layout, options):
    world = pair["admissible"][0]
    assignment = ", ".join(f"{name}={str(bool(world & (8 >> i))).lower()}"
                           for i, name in enumerate("abcd"))
    scope = "only the assignment shown below" if label == SHORT_SCOPE else "all 16 assignments"
    head = (f"{pair['description']} Fixed assumptions: {pair['premise']}. "
            f"Revised assumption: {pair['revised']}. Conclusion: {pair['target']}.\n")
    evidence = REPORTS[layout].format(scope=scope, allowed=1, passed=1, failed=0)
    return f"{head}{evidence} The eligible assignment observed was {assignment}.{QUESTION}{options}"


def prepare_fold(cases, pairs, reference, family, index):
    config = reference["config"]
    reference_fold = reference["folds"][family]
    training_families = [name for name in cases if name != family]
    seed = config["seed"] + index
    _, ordinary, order_ids = training_items(
        cases, training_families, [tuple(order) for order in config["mixed_orders"]], seed,
    )
    if order_ids != reference_fold["mixed_order_ids"]:
        raise ValueError(f"Training order assignments differ from the comparator for {family}")

    paired = []
    manifest = []
    rows_per_family = len(LABELS) * len(LAYOUTS)
    for i, item in enumerate(ordinary):
        label, layout, order, prompt = item
        training_family = training_families[i // rows_per_family]
        pair_id = None
        if label in (SHORT_SCOPE, FULL_SCOPE):
            pair = pairs[training_family][LAYOUTS.index(layout)]
            _, options = prompt.split(QUESTION, 1)
            prompt = paired_prompt(pair, label, layout, options)
            pair_id = pair["id"]
        paired.append((label, layout, order, prompt))
        manifest.append({"family": training_family, "label": label, "wording": layout,
                         "order": order, "pair_id": pair_id})
    return paired, manifest


def run(args, reference, reference_hash, prepared):
    config = reference["config"]
    pairs = reference["pair_cases"]
    cases = reference["training_cases"]
    orders = config["test_orders"]
    output = {"config": config, "comparator_sha256": reference_hash, "comparator_arm": "control_mixed",
              "folds": {}}
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved[key] != value for key, value in output.items() if key != "folds"):
            raise ValueError("Existing results use a different comparator")
        output = saved

    device = get_device()
    print(f"Running on {device}; verified {sum(map(len, pairs.values()))} Lean coverage cases", flush=True)
    model, tok = load_model_and_tokenizer(MODEL, device)
    model.requires_grad_(False)
    tok.padding_side = "left"
    token_ids = label_token_ids(tok)
    if len(set(token_ids.values())) != len(LABELS):
        raise ValueError(f"Non-distinct verdict tokens: {token_ids}")
    ids = torch.tensor([token_ids[label] for label in LABELS], device=device)

    for i, family in enumerate(cases):
        if family in output["folds"]:
            continue
        reference_fold = reference["folds"][family]
        comparator = reference_fold["arms"]["control_mixed"]
        items, case_ids = evaluation_items(pairs[family], orders)
        test = list(batches(tok, device, items, config["batch_size"]))
        baseline = predict(model, test, ids)
        if score_rows(items, case_ids, baseline) != reference_fold["baseline"]:
            raise RuntimeError(f"Unedited checkpoint differs from the comparator for {family}")

        train_items, manifest = prepared[family]
        training = list(batches(tok, device, train_items, config["batch_size"]))
        layers = comparator["layers"]
        weights = {layer: model.model.layers[layer].mlp.down_proj.weight for layer in layers}
        original = {layer: weight.detach().to("cpu", copy=True) for layer, weight in weights.items()}
        print(f"{family}: control layers {layers}; six matched training pairs and 12 decisive anchors", flush=True)
        lora, ratios, losses = train(model, training, ids, layers, config["steps"], config["lr"], config["seed"] + i)
        try:
            lora.merge_into_weights()
            edited = predict(model, test, ids)
        finally:
            with torch.no_grad():
                for layer, weight in weights.items():
                    weight.copy_(original[layer])
        if any(not torch.equal(weight.detach().cpu(), original[layer]) for layer, weight in weights.items()):
            raise RuntimeError(f"Weight restoration failed for {family}")
        if not torch.equal(predict(model, test, ids), baseline):
            raise RuntimeError(f"Restored evaluation logits changed for {family}")
        rows = score_rows(items, case_ids, edited)
        counts = paired_counts(rows)
        output["folds"][family] = {
            "layers": layers, "training_manifest": manifest, "losses": losses, "norm_ratios": ratios,
            "exact_weight_restore": True, "restored_label_logit_max_delta": 0.0,
            "comparator_counts": comparator["counts"], "counts": counts, "predictions": rows,
        }
        write_results(args.output, output)
        print(f"  ordinary {comparator['counts']}, paired {counts}; loss {losses[0]:.3f} → {losses[-1]:.3f}", flush=True)
        del lora


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default=shutil.which("lean") or next(ROOT.glob(".toolchains/lean-*/bin/lean"), None))
    parser.add_argument("--reference", type=Path, default=Path("results/lean_order_augmentation.json"))
    parser.add_argument("--output", type=Path, default=Path("results/lean_paired_training.json"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.lean is None:
        parser.error("supply a Lean executable")
    reference_data = args.reference.read_bytes()
    reference = json.loads(reference_data)
    if reference["config"]["model"] != MODEL:
        raise ValueError("The comparator must use the same model")
    cases, pairs = lean_cases(args.lean), pair_cases(args.lean)
    if reference["training_cases"] != cases or reference["pair_cases"] != pairs:
        raise ValueError("Lean cases differ from the comparator")
    prepared = {
        family: prepare_fold(cases, pairs, reference, family, i) for i, family in enumerate(cases)
    }
    if args.check_only:
        for family, (_, manifest) in prepared.items():
            print(f"{family}: {len(manifest)} prompts; "
                  f"{sum(row['pair_id'] is not None for row in manifest)} paired reports")
        return
    run(args, reference, hashlib.sha256(reference_data).hexdigest(), prepared)


if __name__ == "__main__":
    main()
