"""Compare cross-entropy and a weaker-verdict margin penalty on Lean coverage pairs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_lean_lofo import (
    DEFINITIONS, LABELS, ROOT, batches, label_token_ids, lean_cases, predict, train,
)
from scripts.run_lean_order_augmentation import (
    FULL_SCOPE, MODEL, SHORT_SCOPE, evaluation_items, pair_cases, paired_counts,
    score_rows, write_results,
)
from scripts.run_lean_paired_training import paired_prompt, prepare_fold
from src.activations import get_device, load_model_and_tokenizer

MARGIN = 1.0
MARGIN_WEIGHT = 0.5
ARMS = ("cross_entropy", "pair_margin")


def assign_pair_orders(orders, anchors, n_pairs, seed):
    """Use distinct permutations, cover every target position, and balance order counts."""
    anchor_counts = Counter(int(row["order"].removeprefix("train_")) for row in anchors)
    eligible = [
        subset for subset in itertools.combinations(range(len(orders)), n_pairs)
        if all({orders[i].index(label) for i in subset} == set(range(len(LABELS)))
               for label in (SHORT_SCOPE, FULL_SCOPE))
    ]
    if not eligible:
        raise ValueError("Cannot cover every target position with these training permutations")
    expected = (len(anchors) + 2 * n_pairs) / len(orders)

    def imbalance(subset):
        return sum((anchor_counts[i] + 2 * (i in subset) - expected) ** 2
                   for i in range(len(orders)))

    best = min(map(imbalance, eligible))
    rng = random.Random(seed)
    selected = list(rng.choice([subset for subset in eligible if imbalance(subset) == best]))
    rng.shuffle(selected)
    return selected


def objective_fold(cases, pairs, reference, family, index):
    data, manifest = prepare_fold(cases, pairs, reference, family, index)
    config = reference["config"]
    lookup = {case["id"]: case for items in pairs.values() for case in items}
    anchors = []
    distinct = {}
    for item, row in zip(data, manifest):
        if row["pair_id"] is None:
            anchors.append((item, row))
        else:
            distinct.setdefault((row["pair_id"], row["wording"]), row)
    orders = config["mixed_orders"]
    selected = assign_pair_orders(orders, [row for _, row in anchors], len(distinct), config["seed"] + index)
    arranged = []
    for ((pair_id, layout), source), i in zip(distinct.items(), selected):
        options = "; ".join(f"{label} ({DEFINITIONS[label]})" for label in orders[i]) + ".\nVerdict:"
        order = f"train_{i}"
        for label in (SHORT_SCOPE, FULL_SCOPE):
            prompt = paired_prompt(lookup[pair_id], label, layout, options)
            item = (label, layout, order, prompt)
            arranged.append((item, {**source, "label": label, "order": order}))
    arranged.extend(anchors)
    return [item for item, _ in arranged], [row for _, row in arranged]


def weaker_verdict_loss(scores, targets, pair_indices):
    mask = F.one_hot(targets, num_classes=scores.shape[1]).bool()
    correct = scores.gather(1, targets[:, None]).squeeze(1)
    alternatives = scores.masked_fill(mask, -torch.inf).amax(dim=1)
    margins = correct - alternatives
    return F.relu(MARGIN - margins[pair_indices].amin(dim=1))


def prepare_auxiliary_loss(manifest, batch_size, device):
    all_pairs = {}
    for i, row in enumerate(manifest):
        if row["pair_id"] is not None:
            key = row["pair_id"], row["wording"]
            all_pairs.setdefault(key, []).append(i)
    local_pairs = {}
    for positions in all_pairs.values():
        if len(positions) != 2 or positions[0] // batch_size != positions[1] // batch_size:
            raise ValueError("Training pairs must stay in the same batch")
        if manifest[positions[0]]["order"] != manifest[positions[1]]["order"]:
            raise ValueError("Both reports must use the same order")
        batch = positions[0] // batch_size
        local_pairs.setdefault(batch, []).append([i % batch_size for i in positions])
    indices = {batch: torch.tensor(positions, device=device) for batch, positions in local_pairs.items()}

    def auxiliary(scores, target, batch):
        if batch not in indices:
            return scores.new_zeros(())
        return MARGIN_WEIGHT * weaker_verdict_loss(scores, target, indices[batch]).sum() / len(all_pairs)

    return auxiliary


def run(args, reference, reference_hash, prepared):
    config = reference["config"]
    pairs = reference["pair_cases"]
    output = {"config": config, "reference_sha256": reference_hash, "margin": MARGIN,
              "margin_weight": MARGIN_WEIGHT, "folds": {}}
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved[key] != value for key, value in output.items() if key != "folds"):
            raise ValueError("Existing results use different experiment inputs")
        output = saved

    device = get_device()
    print(f"Running on {device}; hinge margin {MARGIN} with weight {MARGIN_WEIGHT}", flush=True)
    model, tok = load_model_and_tokenizer(MODEL, device)
    model.requires_grad_(False)
    tok.padding_side = "left"
    token_ids = label_token_ids(tok)
    if len(set(token_ids.values())) != len(LABELS):
        raise ValueError(f"Non-distinct verdict tokens: {token_ids}")
    ids = torch.tensor([token_ids[label] for label in LABELS], device=device)

    for i, (family, (train_items, manifest)) in enumerate(prepared.items()):
        fold = output["folds"].setdefault(family, {"training_manifest": manifest, "arms": {}})
        if fold["training_manifest"] != manifest:
            raise ValueError(f"Training manifest changed for {family}")
        if len(fold["arms"]) == len(ARMS):
            continue
        reference_fold = reference["folds"][family]
        layers = reference_fold["arms"]["control_mixed"]["layers"]
        items, case_ids = evaluation_items(pairs[family], config["test_orders"])
        test = list(batches(tok, device, items, config["batch_size"]))
        baseline = predict(model, test, ids)
        if score_rows(items, case_ids, baseline) != reference_fold["baseline"]:
            raise RuntimeError(f"Unedited checkpoint differs from the reference for {family}")
        training = list(batches(tok, device, train_items, config["batch_size"]))
        auxiliary = prepare_auxiliary_loss(manifest, config["batch_size"], device)
        weights = {layer: model.model.layers[layer].mlp.down_proj.weight for layer in layers}
        original = {layer: weight.detach().to("cpu", copy=True) for layer, weight in weights.items()}
        print(f"{family}: matched layers {layers}", flush=True)

        for arm in ARMS:
            if arm in fold["arms"]:
                continue
            addon = auxiliary if arm == "pair_margin" else None
            lora, ratios, losses = train(
                model, training, ids, layers, config["steps"], config["lr"], config["seed"] + i,
                auxiliary_loss=addon,
            )
            try:
                lora.merge_into_weights()
                edited = predict(model, test, ids)
            finally:
                with torch.no_grad():
                    for layer, weight in weights.items():
                        weight.copy_(original[layer])
            if any(not torch.equal(weight.detach().cpu(), original[layer]) for layer, weight in weights.items()):
                raise RuntimeError(f"Weight restoration failed for {family}/{arm}")
            if not torch.equal(predict(model, test, ids), baseline):
                raise RuntimeError(f"Restored evaluation logits changed for {family}/{arm}")
            rows = score_rows(items, case_ids, edited)
            counts = paired_counts(rows)
            fold["arms"][arm] = {
                "layers": layers, "losses": losses, "norm_ratios": ratios, "counts": counts, "predictions": rows,
                "exact_weight_restore": True, "restored_label_logit_max_delta": 0.0,
            }
            write_results(args.output, output)
            print(f"  {arm}: {counts}; loss {losses[0]:.3f} → {losses[-1]:.3f}", flush=True)
            del lora


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default=shutil.which("lean") or next(ROOT.glob(".toolchains/lean-*/bin/lean"), None))
    parser.add_argument("--reference", type=Path, default=Path("results/lean_order_augmentation.json"))
    parser.add_argument("--output", type=Path, default=Path("results/lean_pair_objective.json"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.lean is None:
        parser.error("supply a Lean executable")
    reference_data = args.reference.read_bytes()
    reference = json.loads(reference_data)
    if reference["config"]["model"] != MODEL:
        raise ValueError("The reference must use the same model")
    cases, pairs = lean_cases(args.lean), pair_cases(args.lean)
    if reference["training_cases"] != cases or reference["pair_cases"] != pairs:
        raise ValueError("Lean cases differ from the reference")
    prepared = {
        family: objective_fold(cases, pairs, reference, family, i) for i, family in enumerate(cases)
    }
    if args.check_only:
        for family, (items, manifest) in prepared.items():
            prepare_auxiliary_loss(manifest, reference["config"]["batch_size"], torch.device("cpu"))
            print(f"{family}: {len(items)} prompts; "
                  f"{sum(row['pair_id'] is not None for row in manifest) // 2} same-order pairs")
        return
    run(args, reference, hashlib.sha256(reference_data).hexdigest(), prepared)


if __name__ == "__main__":
    main()
