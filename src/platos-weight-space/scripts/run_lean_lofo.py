"""Cross-fitted layer selection and matched LoRA controls on Lean A3 cases."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import shutil
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_contrastive_edit_probe import DownProjLoRA
from scripts.run_core_prior_probe import LABELS, _free, label_token_ids
from src.activations import get_device, load_model_and_tokenizer

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "src/kant-transcendental/experiments"
MODELS = ("unsloth/gemma-2-2b", "unsloth/Llama-3.2-3B", "Qwen/Qwen2.5-7B")
DEFINITIONS = {
    "preserved": "all admissible assignments satisfy the conclusion and at least one exists",
    "refuted": "an admissible assignment falsifies the conclusion",
    "inconsistent": "there are no admissible assignments",
    "undetermined": "the reported evidence leaves the verdict open",
}
# Each tuple lists scope, assignments admitted, and conclusion checks for those admitted.
# The holdout layouts and evidence wording are excluded from fitting and layer selection.
REPORTS = {
    "train_a": "The verifier checked {scope}. It admitted {allowed} and found {passed} true and {failed} false outcomes.",
    "train_b": "Lean report: {allowed} met the assumptions among {scope}; the target held in {passed} and failed in {failed}.",
    "held_prose": "From a search covering {scope}, the assumptions kept {allowed}. Of these, {failed} contradicted the claim and {passed} agreed with it.",
    "held_ledger": "Search log\ncoverage = {scope}\neligible rows = {allowed}\nclaim false = {failed}\nclaim true = {passed}",
}


def load_a3():
    path = EXPERIMENTS / "05-ollama-proof-transfer.py"
    spec = importlib.util.spec_from_file_location("a3_proof_transfer", path)
    a3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a3)
    return a3


def run_lean(lean: str, commands: list[str]) -> list[str]:
    source = (EXPERIMENTS / "A3ProofTransfer.lean").read_text()
    proc = subprocess.run([lean, "-DwarningAsError=true", "--stdin"],
                          input="\n".join([source, *commands]), text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    return proc.stdout.splitlines()


def lean_cases(lean: str) -> dict:
    a3 = load_a3()
    commands = ["""
def a3Report (premise target : KantTransfer.World → Bool) : String :=
  let indexed := KantTransfer.worlds.zipIdx
  let allowed := indexed.filter fun (w, _) => premise w
  let counters := allowed.filter fun (w, _) => !target w
  (Lean.toJson [allowed.map Prod.snd, counters.map Prod.snd]).compress
"""]
    cases = {}
    for family, (description, fixed, _, target, revisions) in a3.FAMILIES.items():
        cases[family] = {}
        for variant, revised in zip(a3.VARIANTS, revisions):
            premise = a3.lean_predicate(a3.parse(f"({fixed}) and ({revised})"))
            goal = a3.lean_predicate(a3.parse(target))
            key = f"{family}/{variant}"
            commands.append(f'#eval IO.println ("CASE {key} " ++ a3Report {premise} {goal})')
            cases[family][variant] = {
                "description": description, "premise": fixed, "revised": revised, "target": target,
            }
    for line in run_lean(lean, commands):
        if line.startswith("CASE "):
            _, key, result = line.split(" ", 2)
            family, variant = key.split("/")
            allowed, counters = json.loads(result)
            cases[family][variant].update(allowed=allowed, counters=counters)
    for variants in cases.values():
        assert variants["equivalent"]["allowed"] and not variants["equivalent"]["counters"]
        assert variants["changed"]["counters"]
        assert not variants["inconsistent"]["allowed"]
    return cases


def make_items(cases, families, layouts, orders):
    items = []
    for family in families:
        variants = cases[family]
        for label in LABELS:
            case = variants[{
                "preserved": "equivalent", "undetermined": "equivalent",
                "refuted": "changed", "inconsistent": "inconsistent",
            }[label]]
            allowed, counters = case["allowed"], case["counters"]
            if label in ("undetermined", "refuted"):
                witness = (allowed if label == "undetermined" else counters)[0]
                world = ", ".join(f"{name}={str(bool(witness & (8 >> i))).lower()}"
                                  for i, name in enumerate("abcd"))
                scope, n_allowed, passed, failed = f"only the assignment ({world})", 1, int(not counters), int(bool(counters))
            else:
                scope, n_allowed = "all 16 assignments", len(allowed)
                passed, failed = len(allowed) - len(counters), len(counters)
            for layout in layouts:
                evidence = REPORTS[layout].format(scope=scope, allowed=n_allowed, passed=passed, failed=failed)
                head = (f"{case['description']} Fixed assumptions: {case['premise']}. "
                        f"Revised assumption: {case['revised']}. Conclusion: {case['target']}.\n"
                        f"{evidence}\nUse only the reported evidence to choose a verdict: ")
                for order_name, order in orders.items():
                    options = "; ".join(f"{option} ({DEFINITIONS[option]})" for option in order)
                    items.append((label, layout, order_name, head + options + ".\nVerdict:"))
    return items


def batches(tokenizer, device, items, batch_size):
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        enc = tokenizer([item[3] for item in chunk], padding=True, return_tensors="pt").to(device)
        enc["position_ids"] = (enc["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
        yield chunk, enc


def logits(model, enc, ids):
    return model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].index_select(1, ids).float()


@torch.no_grad()
def select_layers(model, batches_train, ids, count):
    layers = model.model.layers
    masks = [{label: torch.tensor([item[0] == label for item in chunk], device=ids.device)
              for label in LABELS} for chunk, _ in batches_train]
    sums = [None] * len(layers)

    def capture(index, masks_for_batch):
        def hook(_module, _inputs, out):
            x = out[:, -1].float()
            diff = (x[masks_for_batch["undetermined"]].sum(0)
                    - x[masks_for_batch["preserved"]].sum(0))
            sums[index] = diff if sums[index] is None else sums[index] + diff
        return hook

    baseline = []
    for (_, enc), mask in zip(batches_train, masks):
        handles = [layer.register_forward_hook(capture(i, mask)) for i, layer in enumerate(layers)]
        try:
            baseline.append(logits(model, enc, ids))
        finally:
            for handle in handles:
                handle.remove()

    n_single = sum(item[0] == "undetermined" for chunk, _ in batches_train for item in chunk)
    effects = []
    for index, (layer, total) in enumerate(zip(layers, sums)):
        vector = total / n_single

        def patch(_module, _inputs, out):
            out = out.clone()
            out[:, -1] += vector.to(out.dtype)
            return out

        shifts = {label: [] for label in LABELS}
        handle = layer.register_forward_hook(patch)
        try:
            for (_, enc), base, mask in zip(batches_train, baseline, masks):
                shift = logits(model, enc, ids) - base
                delta = shift[:, LABELS.index("undetermined")] - shift[:, LABELS.index("preserved")]
                for label in LABELS:
                    shifts[label].extend(delta[mask[label]].tolist())
        finally:
            handle.remove()
        means = {label: sum(values) / len(values) for label, values in shifts.items()}
        single = means["undetermined"]
        selectivity = single - (sum(means.values()) - single) / 3
        effects.append({"layer": index, "selectivity": selectivity, "margin_shifts": means})
    selected = [record["layer"] for record in sorted(effects, key=lambda r: -r["selectivity"])[:count]]
    return sorted(selected), effects


def matched_layers(selected, depth, seed):
    rng = random.Random(seed)
    available = set(range(depth)) - set(selected)
    controls = []
    for layer in selected:
        # Sample among the five nearest unused layers for comparable depth.
        near = sorted(available, key=lambda other: (abs(layer - other), other))[:5]
        chosen = rng.choice(near)
        controls.append(chosen)
        available.remove(chosen)
    return sorted(controls)


def train(model, data, ids, layers, steps, lr, seed, *, auxiliary_loss=None):
    torch.manual_seed(seed)
    lora = DownProjLoRA(model, layers, rank=2, max_norm_ratio=0.03, device=ids.device)
    opt = torch.optim.Adam(lora.parameters(), lr=lr)
    n_items = sum(len(chunk) for chunk, _ in data)
    targets = [torch.tensor([LABELS.index(item[0]) for item in chunk], device=ids.device)
               for chunk, _ in data]
    losses = []
    lora.attach()
    try:
        for _ in range(steps):
            opt.zero_grad()
            total = 0.0
            for batch_index, ((_, enc), target) in enumerate(zip(data, targets)):
                scores = logits(model, enc, ids)
                loss = F.cross_entropy(scores, target, reduction="sum") / n_items
                if auxiliary_loss is not None:
                    loss = loss + auxiliary_loss(scores, target, batch_index)
                loss.backward()
                total += loss.item()
            opt.step()
            ratios = lora.clamp_norms()
            losses.append(total)
    finally:
        lora.detach()
    return lora, ratios, losses


@torch.no_grad()
def predict(model, data, ids):
    return torch.cat([logits(model, enc, ids).cpu() for _, enc in data])


def records(items, scores):
    return [{"label": label, "wording": layout, "order": order,
             "prediction": LABELS[row.argmax().item()], "logits": dict(zip(LABELS, row.tolist()))}
            for (label, layout, order, _), row in zip(items, scores)]


def run_model(name, cases, args, device, folds, save):
    model, tok = load_model_and_tokenizer(name, device)
    model.requires_grad_(False)
    tok.padding_side = "left"
    label_ids = label_token_ids(tok)
    if len(set(label_ids.values())) != len(LABELS):
        raise ValueError(f"Non-distinct label first tokens: {label_ids}")
    ids = torch.tensor([label_ids[label] for label in LABELS], device=device)
    batch_size = args.batch_size
    count = 2 if "qwen" in name.lower() else 3
    orders = {"default": LABELS, "reversed": LABELS[::-1]}
    shuffled = list(LABELS)
    rng = random.Random(args.seed)
    while True:
        rng.shuffle(shuffled)
        rotations = [tuple(shuffled[i:] + shuffled[:i]) for i in range(len(shuffled))]
        if all(order not in orders.values() for order in rotations):
            break
    orders.update({f"shuffle_{i + 1}": order for i, order in enumerate(rotations)})

    for family_idx, family in enumerate(cases):
        if family in folds:
            continue
        seed = args.seed + family_idx
        train_items = make_items(cases, [f for f in cases if f != family],
                                 ("train_a", "train_b"), {"default": LABELS})
        test_items = make_items(cases, [family], ("train_a", "held_prose", "held_ledger"), orders)
        train_data = list(batches(tok, device, train_items, batch_size))
        test_data = list(batches(tok, device, test_items, batch_size))
        baseline = predict(model, test_data, ids)
        selected, effects = select_layers(model, train_data, ids, count)
        control = matched_layers(selected, len(model.model.layers), seed)
        print(f"{name} {family}: selected {selected}, matched control {control}", flush=True)
        fold = {"orders": orders, "baseline": records(test_items, baseline),
                "selection": effects, "arms": {}}

        for arm, layers in (("selected", selected), ("control", control)):
            weights = {i: model.model.layers[i].mlp.down_proj.weight for i in layers}
            original = {i: weight.detach().to("cpu", copy=True) for i, weight in weights.items()}
            lora, ratios, losses = train(model, train_data, ids, layers, args.steps, args.lr, seed)
            try:
                lora.merge_into_weights()
                edited = predict(model, test_data, ids)
            finally:
                with torch.no_grad():
                    for i, weight in weights.items():
                        weight.copy_(original[i])
            exact = all(torch.equal(weight.detach().cpu(), original[i]) for i, weight in weights.items())
            restored = predict(model, test_data, ids)
            if not exact or not torch.equal(restored, baseline):
                raise RuntimeError(f"Fold baseline drift after restoring {name}/{family}/{arm}")

            fold["arms"][arm] = {
                "layers": layers, "norm_ratios": ratios, "losses": losses,
                "exact_weight_restore": exact, "restored_label_logit_max_delta": 0.0,
                "predictions": records(test_items, edited),
            }
            held = [row for row in records(test_items, edited) if row["wording"].startswith("held_")]
            hits = sum(row["prediction"] == row["label"] for row in held)
            print(f"  {arm}: held wording {hits}/{len(held)} across orders, loss {losses[0]:.3f} → {losses[-1]:.3f}", flush=True)
            del lora, original, weights
        folds[family] = fold
        save()
    del model, tok
    _free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundled_lean = next(ROOT.glob(".toolchains/lean-*/bin/lean"), None)
    parser.add_argument("--lean", default=shutil.which("lean") or bundled_lean, type=str)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("results/lean_lofo.json"))
    parser.add_argument("--cases-only", action="store_true")
    args = parser.parse_args()
    if args.lean is None:
        parser.error("supply the Lean executable with --lean")
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    cases = lean_cases(args.lean)
    if args.cases_only:
        print(json.dumps(cases, indent=2))
        return
    config = {"steps": args.steps, "lr": args.lr, "seed": args.seed, "batch_size": args.batch_size}
    device = get_device()
    print(f"Running on {device}; Lean enumerated {sum(map(len, cases.values()))} cases", flush=True)
    if args.output.exists():
        out = json.loads(args.output.read_text())
        if out["config"] != config or out["cases"] != cases:
            parser.error("existing results use different settings; select a new --output")
    else:
        out = {"config": config, "cases": cases, "models": {}}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pending = args.output.with_suffix(".tmp")
        pending.write_text(json.dumps(out, separators=(",", ":")) + "\n")
        pending.replace(args.output)

    for name in args.models:
        run_model(name, cases, args, device, out["models"].setdefault(name, {}), save)


if __name__ == "__main__":
    main()
