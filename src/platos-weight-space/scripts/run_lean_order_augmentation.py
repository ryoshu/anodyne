"""Compare Qwen label-order augmentation on matched Lean coverage pairs."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import shutil
from pathlib import Path

import torch

from scripts.run_lean_lofo import (
    DEFINITIONS, LABELS, ROOT, batches, label_token_ids, lean_cases, load_a3,
    make_items, predict, records, run_lean, train,
)
from src.activations import get_device, load_model_and_tokenizer

MODEL = "Qwen/Qwen2.5-7B"
SHORT_SCOPE = "undetermined"
FULL_SCOPE = "preserved"
PAIR_WORDING = {
    "audit": ("Audit note. The audit {scope}. In the inspected material, one row was eligible, "
              "one eligible row agreed with the claim, and zero disagreed. The eligible row was {world}."),
    "register": ("Inspection register\nWindow: {scope}\nQualifying entries: 1\n"
                 "Claim confirmed: 1\nClaim contradicted: 0\nQualifying entry: {world}"),
}
SCOPES = {
    "audit": {SHORT_SCOPE: "was limited to inspection of the displayed row",
              FULL_SCOPE: "covered the entire Boolean universe"},
    "register": {SHORT_SCOPE: "displayed row alone", FULL_SCOPE: "complete truth table"},
}
# Lean enumerates restrictions and returns only true singletons.
LEAN_SINGLETONS = """
abbrev Restriction := List (Option Bool)
def restrictions : Nat → List Restriction
  | 0 => [[]]
  | n + 1 => [none, some false, some true].flatMap fun bit =>
      (restrictions n).map fun tail => bit :: tail

def fits (mask : Restriction) (world : KantTransfer.World) : Bool :=
  let (a, b, c, d) := world
  (mask.zip [a,b,c,d]).all fun (expected, actual) => expected.getD actual == actual

def a3Singletons (base target : KantTransfer.World → Bool)
    (revisions : List (KantTransfer.World → Bool)) : String :=
  let candidates := revisions.zipIdx.flatMap fun (rev, r) =>
    (restrictions 4).zipIdx.filterMap fun (mask, m) =>
      match KantTransfer.worlds.zipIdx.filter (fun (w, _) => base w && rev w && fits mask w) with
      | [(w, i)] => if target w then some [r, m, i] else none
      | _ => none
  (Lean.toJson candidates).compress
"""


def pair_cases(lean):
    a3 = load_a3()
    commands = [LEAN_SINGLETONS]
    family_info = {}

    def pred(expr):
        return a3.lean_predicate(a3.parse(expr))

    for family, (description, fixed, original, target, variants) in a3.FAMILIES.items():
        revisions = ["True", original, *variants]
        revision_list = ", ".join(map(pred, revisions))
        commands.append(f'#eval IO.println ("PAIR {family} " ++ a3Singletons '
                        f'{pred(fixed)} {pred(target)} [{revision_list}])')
        family_info[family] = description, fixed, target, revisions

    masks = list(itertools.product((None, False, True), repeat=4))
    paired = {}
    for line in run_lean(lean, commands):
        if not line.startswith("PAIR "):
            continue
        _, family, rows = line.split(" ", 2)
        description, fixed, target, revisions = family_info[family]
        candidates = sorted(json.loads(rows), key=lambda row: (
            sum(bit is not None for bit in masks[row[1]]), row[0], row[1], row[2],
        ))
        chosen = {}
        for revision, mask, world in candidates:
            literals = [name if bit else f"not {name}"
                        for name, bit in zip("abcd", masks[mask]) if bit is not None]
            revised = " and ".join(f"({expr})" for expr in [revisions[revision], *literals] if expr != "True")
            chosen.setdefault(world, {
                "id": f"{family}/{world}", "description": description, "premise": fixed,
                "revised": revised or "True", "target": target,
                "admissible": [world], "countermodels": [],
            })
            if len(chosen) == 4:
                break
        if len(chosen) < 2:
            raise ValueError(f"Too few distinct Lean witnesses in {family}")
        paired[family] = list(chosen.values())
    if set(paired) != set(family_info):
        raise ValueError("Lean did not emit all pair families")
    checks = []
    for rows in paired.values():
        for row in rows:
            premise = pred(f"({row['premise']}) and ({row['revised']})")
            world = a3.lean_worlds([a3.WORLDS[row["admissible"][0]]])
            checks.extend([
                f"example : KantTransfer.admissible {premise} = {world} := by decide",
                f"example : KantTransfer.countermodels {premise} {pred(row['target'])} = [] := by decide",
            ])
    run_lean(lean, checks)
    return paired


def rotations(order):
    return [order[i:] + order[:i] for i in range(len(order))]


def training_orders(test_orders):
    seen_cycle = rotations(LABELS)
    unseen = set(test_orders.values()) - {LABELS}
    if set(seen_cycle) & unseen:
        raise ValueError("The default rotation cycle intersects the unseen test orders")
    for order in itertools.permutations(LABELS):
        alternative = rotations(order)
        if not set(alternative).intersection([*seen_cycle, *unseen]):
            return seen_cycle + alternative
    raise ValueError("No balanced training permutations disjoint from the unseen test orders")


def training_items(cases, families, mixed_orders, seed):
    layouts = ("train_a", "train_b")
    default = make_items(cases, families, layouts, {"default": LABELS})
    variants = [make_items(cases, families, layouts, {f"train_{i}": order})
                for i, order in enumerate(mixed_orders)]
    order_ids = list(range(len(variants))) * (len(default) // len(variants))
    rng = random.Random(seed)
    for _ in range(10000):
        rng.shuffle(order_ids)
        if all({mixed_orders[order_ids[i]].index(label) for i, item in enumerate(default)
                if item[0] == label} == set(range(len(LABELS))) for label in LABELS):
            mixed = [variants[order_id][i] for i, order_id in enumerate(order_ids)]
            return default, mixed, order_ids
    raise RuntimeError("Unable to balance target positions")


def evaluation_items(pairs, orders):
    items, case_ids = [], []
    for pair in pairs:
        head = (f"{pair['description']} Fixed assumptions: {pair['premise']}. "
                f"Revised assumption: {pair['revised']}. Conclusion: {pair['target']}.\n")
        world = pair["admissible"][0]
        assignment = ", ".join(f"{name}={str(bool(world & (8 >> i))).lower()}"
                               for i, name in enumerate("abcd"))
        for layout, template in PAIR_WORDING.items():
            for label in (SHORT_SCOPE, FULL_SCOPE):
                evidence = template.format(scope=SCOPES[layout][label], world=assignment)
                for order_name, order in orders.items():
                    options = "; ".join(f"{option} ({DEFINITIONS[option]})" for option in order)
                    prompt = f"{head}{evidence}\nUse only the reported evidence to choose a verdict: {options}.\nVerdict:"
                    items.append((label, layout, order_name, prompt))
                    case_ids.append(pair["id"])
    return items, case_ids


def score_rows(items, case_ids, scores):
    rows = records(items, scores)
    for row, case_id in zip(rows, case_ids):
        row["case_id"] = case_id
    return rows


def paired_counts(rows):
    groups = {}
    for row in rows:
        if row["order"].startswith("shuffle_"):
            key = row["case_id"], row["wording"]
            groups.setdefault(key, {}).setdefault(row["order"], []).append(row["label"] == row["prediction"])
    per_order = [all(hits) for group in groups.values() for hits in group.values()]
    all_orders = [all(all(hits) for hits in group.values()) for group in groups.values()]
    return {"per_order": [sum(per_order), len(per_order)], "all_orders": [sum(all_orders), len(all_orders)]}


def write_results(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    pending.replace(path)


def run(args, cases, pairs, previous):
    previous_folds = previous["models"][MODEL]
    orders = {key: tuple(order) for key, order in previous_folds[next(iter(cases))]["orders"].items()}
    mixed_orders = training_orders(orders)
    config = json.loads(json.dumps({
        "model": MODEL, "steps": args.steps, "lr": args.lr, "seed": args.seed,
        "batch_size": args.batch_size, "test_orders": orders, "mixed_orders": mixed_orders,
    }))
    designated_layers = {
        family: {arm: row["layers"] for arm, row in fold["arms"].items()}
        for family, fold in previous_folds.items()
    }
    output = {"config": config, "training_cases": cases, "pair_cases": pairs,
              "designated_layers": designated_layers, "folds": {}}
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved[key] != val for key, val in output.items() if key != "folds"):
            raise ValueError("Existing results have different experiment inputs")
        output = saved

    device = get_device()
    model, tok = load_model_and_tokenizer(MODEL, device)
    model.requires_grad_(False)
    tok.padding_side = "left"
    label_ids = label_token_ids(tok)
    if len(set(label_ids.values())) != len(LABELS):
        raise ValueError(f"Non-distinct label tokens: {label_ids}")
    ids = torch.tensor([label_ids[label] for label in LABELS], device=device)
    print(f"Running on {device}; Lean produced {sum(map(len, pairs.values()))} distinct coverage pairs", flush=True)

    for i, family in enumerate(cases):
        fold = output["folds"].setdefault(family, {"arms": {}})
        if len(fold["arms"]) == 4:
            continue
        seed = args.seed + i
        default, mixed, order_ids = training_items(cases, [f for f in cases if f != family], mixed_orders, seed)
        train_batches = {key: list(batches(tok, device, rows, args.batch_size))
                         for key, rows in (("default", default), ("mixed", mixed))}
        items, case_ids = evaluation_items(pairs[family], orders)
        test = list(batches(tok, device, items, args.batch_size))
        baseline = predict(model, test, ids)
        probe = predict(model, test[:1], ids)
        baseline_rows = score_rows(items, case_ids, baseline)
        if "baseline" in fold and fold["baseline"] != baseline_rows:
            raise RuntimeError(f"Fresh checkpoint did not reproduce the saved baseline in {family}")
        fold.update(baseline=baseline_rows, mixed_order_ids=order_ids)
        print(f"{family}: Lean pairs={len(pairs[family])}, unedited={paired_counts(baseline_rows)}", flush=True)

        for layer_kind, layers in designated_layers[family].items():
            weights = {layer: model.model.layers[layer].mlp.down_proj.weight for layer in layers}
            original = {layer: weight.detach().to("cpu", copy=True) for layer, weight in weights.items()}
            for order_kind, data in train_batches.items():
                arm = f"{layer_kind}_{order_kind}"
                if arm in fold["arms"]:
                    continue
                lora, ratios, losses = train(model, data, ids, layers, args.steps, args.lr, seed)
                try:
                    lora.merge_into_weights()
                    edited = predict(model, test, ids)
                finally:
                    with torch.no_grad():
                        for layer, weight in weights.items():
                            weight.copy_(original[layer])
                if any(not torch.equal(weight.detach().cpu(), original[layer]) for layer, weight in weights.items()):
                    raise RuntimeError(f"Weight restoration failed for {family}/{arm}")
                if not torch.equal(predict(model, test[:1], ids), probe):
                    raise RuntimeError(f"Restored logit probe changed for {family}/{arm}")
                rows = score_rows(items, case_ids, edited)
                counts = paired_counts(rows)
                fold["arms"][arm] = {
                    "layers": layers, "losses": losses, "norm_ratios": ratios,
                    "exact_weight_restore": True, "restored_logit_probe_max_delta": 0.0,
                    "counts": counts, "predictions": rows,
                }
                write_results(args.output, output)
                print(f"  {arm} {layers}: {counts}; loss {losses[0]:.3f} → {losses[-1]:.3f}", flush=True)
                del lora


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default=shutil.which("lean") or next(ROOT.glob(".toolchains/lean-*/bin/lean"), None))
    parser.add_argument("--previous", type=Path, default=Path("results/lean_lofo.json"))
    parser.add_argument("--output", type=Path, default=Path("results/lean_order_augmentation.json"))
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cases-only", action="store_true")
    args = parser.parse_args()
    if args.lean is None or args.steps < 1 or args.batch_size < 1:
        parser.error("supply Lean and positive step and batch counts")
    pairs = pair_cases(args.lean)
    if args.cases_only:
        print(json.dumps(pairs, indent=2))
        return
    cases = lean_cases(args.lean)
    previous = json.loads(args.previous.read_text())
    if previous["cases"] != cases:
        raise ValueError("Training cases differ from the previous layer-selection run")
    run(args, cases, pairs, previous)


if __name__ == "__main__":
    main()
