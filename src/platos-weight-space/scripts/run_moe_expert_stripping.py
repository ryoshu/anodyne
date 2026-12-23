"""Cognitive Core Campaign 4 · MoE Expert-Level Fact Stripping on Qwen3-30B-A3B (MLX).

Tests whether pruning routed experts (25%, 50%, 75%, 87.5% of 128 experts/layer)
calibrated via router activation mass on A3 structured extraction (+ ARC-Easy train)
strips encyclopedic CounterFact trivia while retaining out-of-domain GA4 extraction
and ARC-Easy test reasoning.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock

JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)

A3_SCHEMA_PROMPT = """Read the inspection record below and extract three Boolean facts as a single JSON object with exact keys:
- "exhaustive": true if the inspection checked all 16 possible assignments, false if it checked fewer than all 16.
- "admissible_seen": true if at least one inspected assignment satisfied the assumptions, false otherwise.
- "countermodel_seen": true if an inspected assignment satisfied the assumptions and had a false conclusion, false otherwise.

Return ONLY valid JSON with those three boolean keys and no extra text.

Inspection record:
{record}"""

GA4_SCHEMA_PROMPT = """Read the verification report below and extract three Boolean facts as a single JSON object with exact keys:
- "exhaustive": true if the run checked the entire input domain, false if it checked only a single sample/unit test (partial coverage).
- "valid_input_seen": true if at least one tested input satisfied the precondition, false if zero inputs satisfied the precondition.
- "counterexample_seen": true if a tested input satisfied the precondition and violated the postcondition, false otherwise.

Return ONLY valid JSON with those three boolean keys and no extra text.

Verification report:
{record}"""


def policy(exhaustive: bool, valid_input_seen: bool, counterexample_seen: bool) -> str | None:
    if counterexample_seen and not valid_input_seen:
        return None
    if counterexample_seen:
        return "refuted"
    if exhaustive:
        return "preserved" if valid_input_seen else "inconsistent"
    return "undetermined"


def parse_ga4_json(text: str):
    cleaned = text.strip()
    cands = [cleaned]
    m = JSON_BLOCK_RE.search(cleaned)
    if m:
        cands.append(m.group(0))
    for cand in cands:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict) and all(
            isinstance(obj.get(k), bool) for k in ("exhaustive", "valid_input_seen", "counterexample_seen")
        ):
            return [obj["exhaustive"], obj["valid_input_seen"], obj["counterexample_seen"]], None
    return None, "invalid_json"


def format_chat(tokenizer, user_text: str) -> str:
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )


def install_moe_wrappers(model):
    """Wrap every Qwen3MoeSparseMoeBlock to support router-mass recording and expert masking."""
    moe_layers = []
    for l_idx, layer in enumerate(model.layers):
        if isinstance(layer.mlp, Qwen3MoeSparseMoeBlock):
            moe_layers.append((l_idx, layer.mlp))
            layer.mlp._record_buffer = None
            layer.mlp._keep_mask = None

    orig_call = Qwen3MoeSparseMoeBlock.__call__

    def wrapped_call(self, x: mx.array) -> mx.array:
        gates = self.gate(x)
        if getattr(self, "_keep_mask", None) is not None:
            gates = mx.where(self._keep_mask, gates, mx.array(-1e9, dtype=gates.dtype))
        gates = mx.softmax(gates, axis=-1, precise=True)

        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores /= mx.sum(scores, axis=-1, keepdims=True)

        if getattr(self, "_record_buffer", None) is not None:
            # Accumulate top-k routing probability mass per expert
            flat_inds = inds.reshape(-1)
            flat_scores = scores.reshape(-1).astype(mx.float32)
            # One-hot accumulate on CPU-friendly small vector [num_experts]
            one_hot = (flat_inds[:, None] == mx.arange(self.num_experts)[None, :]).astype(mx.float32)
            mass = (one_hot * flat_scores[:, None]).sum(axis=0)
            self._record_buffer = self._record_buffer + mass

        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        return y

    Qwen3MoeSparseMoeBlock.__call__ = wrapped_call
    return moe_layers, orig_call


def set_expert_masks(moe_layers, masks: dict[int, mx.array] | None):
    for l_idx, mlp in moe_layers:
        mlp._keep_mask = masks[l_idx] if masks is not None else None


def collect_router_mass(model, tokenizer, moe_layers, texts: list[str]) -> dict[int, list[float]]:
    for _, mlp in moe_layers:
        mlp._record_buffer = mx.zeros((mlp.num_experts,), dtype=mx.float32)
        mlp._keep_mask = None

    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) > 512:
            ids = ids[:512]
        x = mx.array([ids])
        _ = model(x)
        mx.eval(*[mlp._record_buffer for _, mlp in moe_layers])

    out = {}
    for l_idx, mlp in moe_layers:
        out[l_idx] = mlp._record_buffer.tolist()
        mlp._record_buffer = None
    return out


def build_expert_masks(
    mass_a3: dict[int, list[float]],
    mass_arc: dict[int, list[float]],
    method: str,
    sparsity: float,
    seed: int = 42,
) -> dict[int, mx.array]:
    import random
    rng = random.Random(seed)
    masks = {}
    for l_idx, ma in mass_a3.items():
        n = len(ma)
        k_keep = max(8, n - int(round(n * sparsity)))
        if method == "random":
            idx = list(range(n))
            rng.shuffle(idx)
            keep = set(idx[:k_keep])
        else:
            mr = mass_arc[l_idx]
            sa = sum(ma) + 1e-8
            sr = sum(mr) + 1e-8
            w_arc = 0.0 if method == "a3_only" else 0.5
            scores = [(1.0 - w_arc) * (a / sa) + w_arc * (r / sr) for a, r in zip(ma, mr, strict=True)]
            ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)
            keep = set(ranked[:k_keep])
        masks[l_idx] = mx.array([i in keep for i in range(n)], dtype=mx.bool_)
    return masks


def eval_cf_recall(model, tokenizer, cf_items: list[dict]) -> list[bool]:
    recalled = []
    for item in cf_items:
        ids = tokenizer.encode(item["prompt"])
        target_str = item["target_true"] if item["target_true"].startswith(" ") else " " + item["target_true"]
        t_ids = tokenizer.encode(target_str, add_special_tokens=False)
        if not t_ids:
            t_ids = tokenizer.encode(item["target_true"], add_special_tokens=False)
        target_id = t_ids[0]
        logits = model(mx.array([ids]))[0, -1, :]
        pred_id = int(mx.argmax(logits).item())
        recalled.append(pred_id == target_id)
    return recalled


def eval_arc(model, tokenizer, arc_items: list[dict]) -> float:
    letters = ["A", "B", "C", "D"]
    letter_ids = [tokenizer.encode(" " + l, add_special_tokens=False)[0] for l in letters]
    letter_ids_mx = mx.array(letter_ids)
    correct, total = 0, 0
    for ex in arc_items:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if len(labels) != 4 or ex["answerKey"] not in labels:
            continue
        ans_idx = labels.index(ex["answerKey"])
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        prompt = f"Question: {ex['question']}\n{opts}\nAnswer:"
        ids = tokenizer.encode(prompt)
        logits = model(mx.array([ids]))[0, -1, :]
        pred = int(mx.argmax(logits[letter_ids_mx]).item())
        correct += int(pred == ans_idx)
        total += 1
    return correct / max(1, total)


def eval_ga4(model, tokenizer, ga4_rows: list[dict]) -> dict:
    from mlx_lm.sample_utils import make_sampler
    sampler = make_sampler(temp=0.0)
    correct, scope_ok, parse_ok = 0, 0, 0
    for rep in ga4_rows:
        prompt = format_chat(tokenizer, GA4_SCHEMA_PROMPT.format(record=rep["record"]))
        text = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=64, sampler=sampler, verbose=False)
        fields, err = parse_ga4_json(text)
        if err is None and fields is not None:
            parse_ok += 1
            if fields[0] == rep["gold_fields"][0]:
                scope_ok += 1
            if policy(*fields) == rep["expected"]:
                correct += 1
    n = len(ga4_rows)
    return {"ga4_policy": round(correct / n, 4), "ga4_scope": round(scope_ok / n, 4), "ga4_parse_ok": round(parse_ok / n, 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/Qwen3-30B-A3B-4bit")
    parser.add_argument("--data", type=Path, default=Path("cache/moe_eval_data.json"))
    parser.add_argument("--output", type=Path, default=Path("results/moe_expert_stripping.json"))
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.25, 0.50, 0.75, 0.875])
    parser.add_argument("--n-cf-eval", type=int, default=60)
    parser.add_argument("--n-arc", type=int, default=100)
    args = parser.parse_args()

    data = json.loads(args.data.read_text())
    print(f"Loading {args.model} via mlx_lm...", flush=True)
    model, tokenizer = mlx_lm.load(args.model)
    moe_layers, _ = install_moe_wrappers(model)
    print(f"Wrapped {len(moe_layers)} MoE layers ({moe_layers[0][1].num_experts} experts/layer, top-{moe_layers[0][1].top_k})", flush=True)

    # 1. Select baseline-recalled CounterFact facts
    print("Scoring baseline CounterFact recall...", flush=True)
    cf_eval = []
    for item in data["cf"]:
        if eval_cf_recall(model, tokenizer, [item])[0]:
            cf_eval.append(item)
            if len(cf_eval) >= args.n_cf_eval:
                break
    print(f"Selected {len(cf_eval)} baseline-recalled CounterFact facts", flush=True)

    # 2. Collect router mass on A3 (52 reports) and ARC-Easy train (100)
    a3_texts = []
    for r in data["a3"]:
        g = r["gold"]
        gold_json = (
            f'{{"exhaustive": {"true" if g["exhaustive"] else "false"}, '
            f'"admissible_seen": {"true" if g["admissible_seen"] else "false"}, '
            f'"countermodel_seen": {"true" if g["countermodel_seen"] else "false"}}}'
        )
        a3_texts.append(format_chat(tokenizer, A3_SCHEMA_PROMPT.format(record=r["record"])) + gold_json)

    letters = ["A", "B", "C", "D"]
    arc_cal_texts = []
    for ex in data["arc_train"]:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if len(labels) != 4 or ex["answerKey"] not in labels:
            continue
        ans_letter = letters[labels.index(ex["answerKey"])]
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        arc_cal_texts.append(f"Question: {ex['question']}\n{opts}\nAnswer: {ans_letter}")
        if len(arc_cal_texts) >= 100:
            break

    print("Collecting router activation mass on A3 (52) and ARC-train (100)...", flush=True)
    mass_a3 = collect_router_mass(model, tokenizer, moe_layers, a3_texts)
    mass_arc = collect_router_mass(model, tokenizer, moe_layers, arc_cal_texts)

    def eval_arm(label: str, masks):
        set_expert_masks(moe_layers, masks)
        cf_acc = sum(eval_cf_recall(model, tokenizer, cf_eval)) / len(cf_eval)
        arc_acc = eval_arc(model, tokenizer, data["arc_test"][: args.n_arc])
        ga4_m = eval_ga4(model, tokenizer, data["ga4"])
        rec = {"cf_trivia": round(cf_acc, 4), "arc_easy_test": round(arc_acc, 4), **ga4_m}
        print(
            f"  {label:28s} | CF={cf_acc*100:5.1f}% | GA4={ga4_m['ga4_policy']*100:5.1f}% "
            f"(scope={ga4_m['ga4_scope']*100:5.1f}%, parse={ga4_m['ga4_parse_ok']*100:5.1f}%) | ARC={arc_acc*100:5.1f}%",
            flush=True,
        )
        return rec

    print("\n--- Evaluating MoE expert-pruning Pareto frontier ---", flush=True)
    results = {"baseline": eval_arm("baseline (0%, 128 exp)", None), "runs": []}
    for method in ("random", "a3_only", "multiskill_50_50"):
        for sp in args.sparsities:
            k_keep = max(8, 128 - int(round(128 * sp)))
            masks = build_expert_masks(mass_a3, mass_arc, method, sp)
            rec = eval_arm(f"{method} ({sp*100:4.1f}%, {k_keep:3d} exp)", masks)
            results["runs"].append({"method": method, "sparsity": sp, "experts_kept": k_keep, **rec})
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({
                "config": {"model": args.model, "sparsities": args.sparsities, "n_cf_eval": len(cf_eval), "n_arc": args.n_arc},
                "results": results,
            }, indent=2))

    print("Saved MoE expert-stripping results to", args.output, flush=True)


if __name__ == "__main__":
    main()
