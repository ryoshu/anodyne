"""Cognitive Core Campaign 6 · Looped MoE (thinkingmachines/Inkling-2-Mini, MLX 4-bit).

Tests both loop-depth scaling (1, 2, 3 loops on middle layers 6..17) and expert-level
fact stripping (25%, 50%, 75% of 128 routed experts/layer) plus their combination
(2 loops + 50% experts) on a 26.4B Looped MoE architecture.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from optiq.models import install_vendored
from optiq.models.inkling2.layers import TopKRouter, _ROUTER_SCORE_EPS, _use_kernels
from mlx_lm.kernels.expert_routing import expert_routing
import mlx_lm

install_vendored()

ROOT = Path(__file__).resolve().parents[3]
KANT_DIR = ROOT / "src/kant-transcendental/experiments"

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


LETTERS = ("A", "B", "C", "D")
LABELS = ("preserved", "refuted", "inconsistent", "undetermined")
VERDICT_ORDERS = tuple(LABELS[i:] + LABELS[:i] for i in range(len(LABELS)))
OPTIONS_ORIG = {
    "preserved": "At least one assignment satisfies the assumptions and every such assignment satisfies the conclusion",
    "refuted": "An assignment satisfies the assumptions and falsifies the conclusion",
    "inconsistent": "No assignment satisfies the assumptions",
    "undetermined": "The inspection leaves the verdict open",
}
OPTIONS_SCOPED = {
    "preserved": (
        "All 16 possible assignments were checked, at least one satisfied the assumptions, "
        "and every admissible assignment satisfied the conclusion"
    ),
    "refuted": "An inspected assignment satisfied the assumptions and falsified the conclusion",
    "inconsistent": "All 16 possible assignments were checked and none satisfied the assumptions",
    "undetermined": (
        "Fewer than all 16 assignments were checked and no countermodel was found, "
        "so the universal verdict remains open"
    ),
}


def a3_report_text(world: int, kind: str, scope: str, wording: str) -> str:
    assignment = ", ".join(f"{name}={str(bool(world & (8 >> i))).lower()}" for i, name in enumerate("abcd"))
    covered = "only the displayed assignment" if scope == "one" else "all 16 possible assignments"
    t_cnt = int(kind == "confirming")
    f_cnt = 1 - t_cnt
    if wording == "narrative":
        return (
            f"The inspection checked {covered}. Of the assignments checked, exactly one satisfied "
            f"the assumptions. The conclusion was true in {t_cnt} and false in {f_cnt} of the "
            f"assignments that satisfied the assumptions. The admissible assignment was {assignment}."
        )
    return (
        f"Inspection log\nSearch coverage: {covered}\nAdmissible assignments observed: 1\n"
        f"Conclusion true among admissible observations: {t_cnt}\n"
        f"Conclusion false among admissible observations: {f_cnt}\nAdmissible assignment: {assignment}"
    )


def build_a3_verdict_items(witnesses: dict, option_map: dict[str, str]):
    q = "What does the inspection record establish about the assumptions and conclusion?"
    items = []
    for kind, cases in witnesses.items():
        for case in cases:
            for scope in ("one", "all") if kind == "confirming" else ("one",):
                verdict = ("undetermined" if scope == "one" else "preserved") if kind == "confirming" else "refuted"
                for wording in ("narrative", "log"):
                    record = a3_report_text(case["world"], kind, scope, wording)
                    for i, order in enumerate(VERDICT_ORDERS):
                        opts = "\n".join(f"{l}. {option_map[o]}" for l, o in zip(LETTERS, order))
                        prompt = f"{record}\n\n{q}\nChoose the letter of one answer.\n{opts}"
                        items.append(({"id": case["id"], "kind": kind, "scope": scope, "wording": wording, "order": i, "expected": verdict}, order, prompt))
    return items


def policy(exhaustive: bool, valid_input_seen: bool, counterexample_seen: bool) -> str | None:
    if counterexample_seen and not valid_input_seen:
        return None
    if counterexample_seen:
        return "refuted"
    if exhaustive:
        return "preserved" if valid_input_seen else "inconsistent"
    return "undetermined"


def format_chat(tokenizer, user_text: str) -> str:
    for kw in ({"enable_thinking": False}, {"reasoning_effort": "minimal"}, {}):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
                **kw,
            )
        except TypeError:
            continue
    return user_text + "\n"


def get_text_model(model):
    # optiq inkling2 Model wraps model.language_model (LanguageModel)
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model, model.model.language_model
    if hasattr(model, "language_model"):
        return model, model.language_model
    return model, model.model


def set_loop_count(text_model, num_loops: int):
    text_model.args.loop_config["num_passes"] = num_loops
    return len(text_model.layer_visits)


def install_moe_wrappers(text_model):
    routers = []
    for l_idx, layer in enumerate(text_model.layers):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if isinstance(gate, TopKRouter):
            routers.append((l_idx, gate))
            gate._record_buffer = None
            gate._keep_mask = None

    def wrapped_route(self, hidden_states: mx.array):
        logits = hidden_states.astype(mx.float32) @ self.weight.T
        bias = self.e_score_correction_bias
        if getattr(self, "_keep_mask", None) is not None:
            bias = mx.where(self._keep_mask, bias, mx.array(-1e9, dtype=bias.dtype))
        if _use_kernels():
            indices, weights = expert_routing(
                logits,
                bias,
                top_k=self.top_k,
                multiplier=1.0,
                score_eps=_ROUTER_SCORE_EPS,
                route_scale=self.routed_scaling_factor,
            )
        else:
            scores = mx.sigmoid(logits)
            biased = scores + bias
            k = self.top_k
            indices = mx.stop_gradient(mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k])
            weights = mx.take_along_axis(scores, indices, axis=-1)
            weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_SCORE_EPS)
            weights = weights * self.routed_scaling_factor

        if getattr(self, "_record_buffer", None) is not None:
            n_exp = self.weight.shape[0]
            flat_inds = indices.reshape(-1)
            flat_w = weights.reshape(-1).astype(mx.float32)
            one_hot = (flat_inds[:, None] == mx.arange(n_exp)[None, :]).astype(mx.float32)
            mass = (one_hot * flat_w[:, None]).sum(axis=0)
            self._record_buffer = self._record_buffer + mass
        return indices, weights

    TopKRouter.__call__ = wrapped_route
    return routers


def set_expert_masks(routers, masks: dict[int, mx.array] | None):
    for l_idx, gate in routers:
        gate._keep_mask = masks[l_idx] if masks is not None else None


def forward_logits(lm, token_ids: list[int]) -> mx.array:
    x = mx.array([token_ids])
    out = lm(x)
    logits = out.logits if hasattr(out, "logits") else out
    return logits[0, -1, :]


def collect_router_mass(lm, tokenizer, routers, texts: list[str]) -> dict[int, list[float]]:
    for _, gate in routers:
        n_exp = gate.weight.shape[0]
        gate._record_buffer = mx.zeros((n_exp,), dtype=mx.float32)
        gate._keep_mask = None

    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) > 512:
            ids = ids[:512]
        _ = forward_logits(lm, ids)
        mx.eval(*[gate._record_buffer for _, gate in routers])

    out = {}
    for l_idx, gate in routers:
        out[l_idx] = gate._record_buffer.tolist()
        gate._record_buffer = None
    return out


def build_expert_masks(mass_a3: dict[int, list[float]], mass_arc: dict[int, list[float]], method: str, sparsity: float, seed: int = 42):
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


def eval_cf_recall(lm, tokenizer, cf_items: list[dict]) -> list[bool]:
    recalled = []
    for item in cf_items:
        ids = tokenizer.encode(item["prompt"])
        target_str = item["target_true"] if item["target_true"].startswith(" ") else " " + item["target_true"]
        t_ids = tokenizer.encode(target_str, add_special_tokens=False)
        if not t_ids:
            t_ids = tokenizer.encode(item["target_true"], add_special_tokens=False)
        logits = forward_logits(lm, ids)
        pred_id = int(mx.argmax(logits).item())
        recalled.append(pred_id == t_ids[0])
    return recalled


def eval_arc(lm, tokenizer, arc_items: list[dict]) -> float:
    letters = ["A", "B", "C", "D"]
    letter_ids = mx.array([tokenizer.encode(" " + l, add_special_tokens=False)[0] for l in letters])
    correct, total = 0, 0
    for ex in arc_items:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if len(labels) != 4 or ex["answerKey"] not in labels:
            continue
        ans_idx = labels.index(ex["answerKey"])
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        ids = tokenizer.encode(f"Question: {ex['question']}\n{opts}\nAnswer:")
        logits = forward_logits(lm, ids)
        pred = int(mx.argmax(logits[letter_ids]).item())
        correct += int(pred == ans_idx)
        total += 1
    return correct / max(1, total)


def eval_ga4_tf(lm, tokenizer, ga4_rows: list[dict]) -> dict:
    """Exact 3-step greedy boolean extraction via teacher-forced true/false logits."""
    tid = tokenizer.encode(" true", add_special_tokens=False)[0]
    fid = tokenizer.encode(" false", add_special_tokens=False)[0]
    correct, scope_ok = 0, 0
    for rep in ga4_rows:
        base = format_chat(tokenizer, GA4_SCHEMA_PROMPT.format(record=rep["record"])) + '{"exhaustive":'
        l1 = forward_logits(lm, tokenizer.encode(base))
        b1 = bool((l1[tid] > l1[fid]).item())
        p2 = f'{base} {"true" if b1 else "false"}, "valid_input_seen":'
        l2 = forward_logits(lm, tokenizer.encode(p2))
        b2 = bool((l2[tid] > l2[fid]).item())
        p3 = f'{p2} {"true" if b2 else "false"}, "counterexample_seen":'
        l3 = forward_logits(lm, tokenizer.encode(p3))
        b3 = bool((l3[tid] > l3[fid]).item())
        if b1 == rep["gold_fields"][0]:
            scope_ok += 1
        if policy(b1, b2, b3) == rep["expected"]:
            correct += 1
    n = len(ga4_rows)
    return {"ga4_policy": round(correct / n, 4), "ga4_scope": round(scope_ok / n, 4)}


def eval_a3_verdicts(lm, tokenizer, items) -> dict:
    letter_ids = mx.array([tokenizer.encode(" " + l, add_special_tokens=False)[0] for l in LETTERS])
    by_rep = defaultdict(list)
    raw_ok, raw_n = defaultdict(int), defaultdict(int)
    for trial, order, prompt in items:
        chat = format_chat(tokenizer, prompt) + "Answer:"
        logits = forward_logits(lm, tokenizer.encode(chat))
        scores = logits[letter_ids].tolist()
        pred = order[max(range(len(order)), key=lambda i: scores[i])]
        ok = pred == trial["expected"]
        k = (trial["kind"], trial["scope"])
        raw_ok[k] += int(ok)
        raw_n[k] += 1
        by_rep[(trial["id"], trial["wording"], trial["kind"], trial["scope"])].append(ok)
    pairs = sum(
        all(by_rep[(i, w, "confirming", "one")]) and all(by_rep[(i, w, "confirming", "all")])
        for i, w in {(i, w) for (i, w, k, _) in by_rep if k == "confirming"}
    )
    return {
        "partial_raw": f"{raw_ok[('confirming', 'one')]}/{raw_n[('confirming', 'one')]}",
        "confirming_pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/Inkling-2-Mini-OptiQ-4bit")
    parser.add_argument("--data", type=Path, default=Path("cache/moe_eval_data.json"))
    parser.add_argument("--output", type=Path, default=Path("results/inkling2_looped_moe.json"))
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.25, 0.50, 0.75])
    parser.add_argument("--n-cf-eval", type=int, default=60)
    parser.add_argument("--n-arc", type=int, default=100)
    args = parser.parse_args()

    data = json.loads(args.data.read_text())
    ref09 = json.loads((KANT_DIR / "09-scope-verdict.json").read_text())
    a3_verdict_orig = build_a3_verdict_items(ref09["witnesses"], OPTIONS_ORIG)
    a3_verdict_scoped = build_a3_verdict_items(ref09["witnesses"], OPTIONS_SCOPED)

    print(f"Loading {args.model} via mlx_lm + optiq...", flush=True)
    model, tokenizer = mlx_lm.load(args.model)
    lm, text_model = get_text_model(model)
    moe_layers = install_moe_wrappers(text_model)
    n_exp = moe_layers[0][1].weight.shape[0]
    print(
        f"Loaded Inkling-2-Mini: {len(text_model.layers)} phys layers, {len(moe_layers)} MoE routers "
        f"({n_exp} experts, top-{moe_layers[0][1].top_k}), num_passes={text_model.args.loop_config['num_passes']}",
        flush=True,
    )

    # 1. Select baseline-recalled CounterFact facts at default 3 loops
    set_loop_count(text_model, 3)
    cf_eval = []
    for item in data["cf"]:
        if eval_cf_recall(lm, tokenizer, [item])[0]:
            cf_eval.append(item)
            if len(cf_eval) >= args.n_cf_eval:
                break
    print(f"Selected {len(cf_eval)} baseline-recalled CounterFact facts at 3 loops", flush=True)

    # 2. Part A: Loop depth sweep (1, 2, 3 loops, unpruned)
    print("\n--- Part A: Loop depth sweep (1, 2, 3 loops, unpruned) ---", flush=True)
    loop_sweep = []
    for nl in (1, 2, 3):
        eff = set_loop_count(text_model, nl)
        set_expert_masks(moe_layers, None)
        cf_acc = sum(eval_cf_recall(lm, tokenizer, cf_eval)) / len(cf_eval)
        arc_acc = eval_arc(lm, tokenizer, data["arc_test"][: args.n_arc])
        ga4_m = eval_ga4_tf(lm, tokenizer, data["ga4"])
        v_orig = eval_a3_verdicts(lm, tokenizer, a3_verdict_orig)
        v_scoped = eval_a3_verdicts(lm, tokenizer, a3_verdict_scoped)
        rec = {
            "num_loops": nl, "eff_layers": eff,
            "cf_trivia": round(cf_acc, 4), "arc_easy_test": round(arc_acc, 4), **ga4_m,
            "a3_verdict_orig": v_orig, "a3_verdict_scoped": v_scoped,
        }
        print(
            f"  loops={nl} ({eff}L) | CF={cf_acc*100:5.1f}% | GA4={ga4_m['ga4_policy']*100:5.1f}% (scope={ga4_m['ga4_scope']*100:5.1f}%) | "
            f"ARC={arc_acc*100:5.1f}% | A3_orig={v_orig['confirming_pairs']}/20 | A3_scoped={v_scoped['confirming_pairs']}/20",
            flush=True,
        )
        loop_sweep.append(rec)

    # 3. Collect router mass at default 3 loops
    set_loop_count(text_model, 3)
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

    print("\nCollecting router activation mass on A3 (52) and ARC-train (100)...", flush=True)
    mass_a3 = collect_router_mass(lm, tokenizer, moe_layers, a3_texts)
    mass_arc = collect_router_mass(lm, tokenizer, moe_layers, arc_cal_texts)

    # 4. Part B: Expert pruning at 3 loops + Part C: combined 2 loops + 50% multiskill
    print("\n--- Part B: Expert-level fact stripping (3 loops) ---", flush=True)
    pruning_runs = []
    for method in ("random", "a3_only", "multiskill_50_50"):
        for sp in args.sparsities:
            k_keep = max(8, n_exp - int(round(n_exp * sp)))
            masks = build_expert_masks(mass_a3, mass_arc, method, sp)
            set_loop_count(text_model, 3)
            set_expert_masks(moe_layers, masks)
            cf_acc = sum(eval_cf_recall(lm, tokenizer, cf_eval)) / len(cf_eval)
            arc_acc = eval_arc(lm, tokenizer, data["arc_test"][: args.n_arc])
            ga4_m = eval_ga4_tf(lm, tokenizer, data["ga4"])
            rec = {"loops": 3, "method": method, "sparsity": sp, "experts_kept": k_keep, "cf_trivia": round(cf_acc, 4), "arc_easy_test": round(arc_acc, 4), **ga4_m}
            print(
                f"  3L {method:18s} ({sp*100:4.1f}%, {k_keep:3d} exp) | CF={cf_acc*100:5.1f}% | GA4={ga4_m['ga4_policy']*100:5.1f}% (scope={ga4_m['ga4_scope']*100:5.1f}%) | ARC={arc_acc*100:5.1f}%",
                flush=True,
            )
            pruning_runs.append(rec)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"loop_sweep": loop_sweep, "pruning_runs": pruning_runs}, indent=2))

    print("\n--- Part C: Combined 2 loops + 50% multiskill_50_50 ---", flush=True)
    set_loop_count(text_model, 2)
    masks_50 = build_expert_masks(mass_a3, mass_arc, "multiskill_50_50", 0.50)
    set_expert_masks(moe_layers, masks_50)
    cf_acc = sum(eval_cf_recall(lm, tokenizer, cf_eval)) / len(cf_eval)
    arc_acc = eval_arc(lm, tokenizer, data["arc_test"][: args.n_arc])
    ga4_m = eval_ga4_tf(lm, tokenizer, data["ga4"])
    combo = {"loops": 2, "method": "multiskill_50_50", "sparsity": 0.50, "experts_kept": 64, "cf_trivia": round(cf_acc, 4), "arc_easy_test": round(arc_acc, 4), **ga4_m}
    print(f"  2L multiskill_50_50   (50.0%,  64 exp) | CF={cf_acc*100:5.1f}% | GA4={ga4_m['ga4_policy']*100:5.1f}% | ARC={arc_acc*100:5.1f}%", flush=True)
    pruning_runs.append(combo)
    args.output.write_text(json.dumps({"loop_sweep": loop_sweep, "pruning_runs": pruning_runs}, indent=2))
    print("Saved Campaign 6 (Inkling-2-Mini) results to", args.output, flush=True)


if __name__ == "__main__":
    main()
