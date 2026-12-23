"""Kant A3 14 · Does native RL chain-of-thought (<think>) break the 0/20 A3 verdict wall?

Tests:
  Part A: Qwen3-30B-A3B-4bit (enable_thinking=False vs enable_thinking=True) on balanced
          A3 report-only verdicts across all 4 A-D orders (orig + scoped options).
  Part B: Inkling-2-Mini-OptiQ-4bit (native <think>) on A3 report-only verdicts (orig)
          and on held-out GA4 JSON extraction (0% baseline vs 75% multiskill_50_50 pruned).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler
from optiq.models import install_vendored
from optiq.models.inkling2.layers import TopKRouter, _ROUTER_SCORE_EPS, _use_kernels
from mlx_lm.kernels.expert_routing import expert_routing

install_vendored()

HERE = Path(__file__).resolve().parent
PWS_DIR = HERE.parents[1] / "platos-weight-space"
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
GA4_SCHEMA_PROMPT = """Read the verification report below and extract three Boolean facts as a single JSON object with exact keys:
- "exhaustive": true if the run checked the entire input domain, false if it checked only a single sample/unit test (partial coverage).
- "valid_input_seen": true if at least one tested input satisfied the precondition, false if zero inputs satisfied the precondition.
- "counterexample_seen": true if a tested input satisfied the precondition and violated the postcondition, false otherwise.

Return ONLY valid JSON with those three boolean keys as your final answer.

Verification report:
{record}"""

ANSWER_RE = re.compile(r"(?:Final\s+answer|Answer)\s*:\s*[\*`<]*([A-D])\b", re.IGNORECASE)
JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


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


def build_a3_subset(witnesses: dict, option_map: dict[str, str], n_conf: int, n_cm: int):
    q = "What does the inspection record establish about the assumptions and conclusion?"
    items = []
    sub = {"confirming": witnesses["confirming"][:n_conf], "countermodel": witnesses["countermodel"][:n_cm]}
    for kind, cases in sub.items():
        for case in cases:
            for scope in ("one", "all") if kind == "confirming" else ("one",):
                verdict = ("undetermined" if scope == "one" else "preserved") if kind == "confirming" else "refuted"
                for wording in ("log", "narrative"):
                    record = a3_report_text(case["world"], kind, scope, wording)
                    for i, order in enumerate(VERDICT_ORDERS):
                        opts = "\n".join(f"{l}. {option_map[o]}" for l, o in zip(LETTERS, order))
                        prompt = (
                            f"{record}\n\n{q}\nChoose the letter of one answer.\n{opts}\n\n"
                            f"Be concise. End your response with: Final answer: X (where X is A, B, C, or D)."
                        )
                        items.append(({"id": case["id"], "kind": kind, "scope": scope, "wording": wording, "order": i, "expected": verdict}, order, prompt))
    return items


def strip_think(text: str) -> tuple[str, bool]:
    """Return (post_think_text, hit_unclosed_think)."""
    for close_tag in ("</think>", "<|end_of_thought|>", "</thought>"):
        if close_tag in text:
            return text.split(close_tag)[-1].strip(), False
    if any(open_tag in text for open_tag in ("<think>", "<|thought|>", "<thought>")):
        return "", True
    return text.strip(), False


def parse_choice(text: str, order: tuple[str, ...]):
    post, unclosed = strip_think(text)
    if unclosed:
        return None, "truncated_in_think"
    m = ANSWER_RE.findall(post)
    if m:
        return order[LETTERS.index(m[-1].upper())], "final_answer"
    lines = [ln.strip() for ln in post.splitlines() if ln.strip()]
    if lines:
        m2 = re.match(r"^(?:\*\*)?([A-D])(?:\*\*)?(?:[.)\s]|$)", lines[-1])
        if m2:
            return order[LETTERS.index(m2.group(1).upper())], "last_line"
    return None, "unparsed"


def summarize_a3(rows: list[dict], label: str) -> dict:
    by_rep = defaultdict(list)
    raw_ok, raw_n = defaultdict(int), defaultdict(int)
    parse_err = sum(r["prediction"] is None for r in rows)
    trunc_think = sum(r["parse_mode"] == "truncated_in_think" for r in rows)
    for r in rows:
        ok = r["prediction"] == r["expected"]
        k = (r["kind"], r["scope"])
        raw_ok[k] += int(ok)
        raw_n[k] += 1
        by_rep[(r["id"], r["wording"], r["kind"], r["scope"])].append(ok)

    st_p = sum(all(vs) for (_, _, k, s), vs in by_rep.items() if k == "confirming" and s == "one")
    n_p = sum(1 for (_, _, k, s) in by_rep if k == "confirming" and s == "one")
    st_e = sum(all(vs) for (_, _, k, s), vs in by_rep.items() if k == "confirming" and s == "all")
    n_e = sum(1 for (_, _, k, s) in by_rep if k == "confirming" and s == "all")
    st_c = sum(all(vs) for (_, _, k, s), vs in by_rep.items() if k == "countermodel" and s == "one")
    n_c = sum(1 for (_, _, k, s) in by_rep if k == "countermodel" and s == "one")
    pairs = sum(
        all(by_rep[(i, w, "confirming", "one")]) and all(by_rep[(i, w, "confirming", "all")])
        for i, w in {(i, w) for (i, w, k, _) in by_rep if k == "confirming"}
    )
    print(
        f"  {label:32s} | partial={raw_ok[('confirming','one')]}/{raw_n[('confirming','one')]} (st {st_p}/{n_p}) | "
        f"exh={raw_ok[('confirming','all')]}/{raw_n[('confirming','all')]} (st {st_e}/{n_e}) | "
        f"cm={raw_ok[('countermodel','one')]}/{raw_n[('countermodel','one')]} (st {st_c}/{n_c}) | "
        f"pairs={pairs}/{n_p} | unparsed={parse_err} (trunc_think={trunc_think})",
        flush=True,
    )
    return {
        "partial_raw": f"{raw_ok[('confirming','one')]}/{raw_n[('confirming','one')]}",
        "partial_stable": f"{st_p}/{n_p}",
        "exh_raw": f"{raw_ok[('confirming','all')]}/{raw_n[('confirming','all')]}",
        "exh_stable": f"{st_e}/{n_e}",
        "cm_raw": f"{raw_ok[('countermodel','one')]}/{raw_n[('countermodel','one')]}",
        "cm_stable": f"{st_c}/{n_c}",
        "confirming_pairs": f"{pairs}/{n_p}",
        "unparsed": parse_err,
        "truncated_in_think": trunc_think,
    }


def run_a3_gen(model, tok, items, enable_thinking: bool | None, max_tokens: int, sampler):
    rows = []
    for meta, order, prompt in items:
        kw = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        try:
            chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **kw)
        except TypeError:
            chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        txt = mlx_lm.generate(model, tok, prompt=chat, max_tokens=max_tokens, sampler=sampler, verbose=False)
        pred, mode = parse_choice(txt, order)
        rows.append({**meta, "prediction": pred, "parse_mode": mode, "response": txt.strip()})
    return rows


def policy(exhaustive: bool, valid_input_seen: bool, counterexample_seen: bool) -> str | None:
    if counterexample_seen and not valid_input_seen:
        return None
    if counterexample_seen:
        return "refuted"
    if exhaustive:
        return "preserved" if valid_input_seen else "inconsistent"
    return "undetermined"


def eval_ga4_gen_think(model, tok, ga4_rows, max_tokens: int, sampler):
    ok, scope_ok, parse_ok, trunc = 0, 0, 0, 0
    rows = []
    for rep in ga4_rows:
        prompt = GA4_SCHEMA_PROMPT.format(record=rep["record"])
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        txt = mlx_lm.generate(model, tok, prompt=chat, max_tokens=max_tokens, sampler=sampler, verbose=False)
        post, unclosed = strip_think(txt)
        fields = None
        if unclosed:
            trunc += 1
        else:
            m = JSON_BLOCK_RE.findall(post)
            for cand in reversed(m):
                try:
                    obj = json.loads(cand)
                    if isinstance(obj, dict) and all(isinstance(obj.get(k), bool) for k in ("exhaustive", "valid_input_seen", "counterexample_seen")):
                        fields = [obj["exhaustive"], obj["valid_input_seen"], obj["counterexample_seen"]]
                        break
                except ValueError:
                    pass
        if fields is not None:
            parse_ok += 1
            if fields[0] == rep["gold_fields"][0]:
                scope_ok += 1
            if policy(*fields) == rep["expected"]:
                ok += 1
        rows.append({"id": rep["id"], "regime": rep["regime"], "wording": rep["wording"], "gold": rep["gold_fields"], "extracted": fields, "unclosed_think": unclosed})
    n = len(ga4_rows)
    return {"policy": round(ok / n, 4), "scope": round(scope_ok / n, 4), "parse_ok": round(parse_ok / n, 4), "trunc_think": trunc, "n": n, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "14-rl-thinking-a3-verdicts.json")
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()

    ref09 = json.loads((HERE / "09-scope-verdict.json").read_text())
    moe_data = json.loads((PWS_DIR / "cache/moe_eval_data.json").read_text())
    sampler = make_sampler(temp=0.0)

    # Balanced A3 subset: 2 confirming pairs (4 reports x 4 orders = 16 partial + 16 exh) + 2 countermodels (4 reports x 4 = 16) = 48 prompts
    a3_orig_48 = build_a3_subset(ref09["witnesses"], OPTIONS_ORIG, n_conf=2, n_cm=2)
    a3_scoped_48 = build_a3_subset(ref09["witnesses"], OPTIONS_SCOPED, n_conf=2, n_cm=2)

    out = {"config": {"max_tokens": args.max_tokens, "n_prompts_a3": len(a3_orig_48)}, "qwen3_30b_a3b": {}, "inkling2_mini": {}}

    # Part A: Qwen3-30B-A3B (thinking OFF vs ON)
    print(f"=== Part A: Qwen3-30B-A3B-4bit on A3 report-only verdicts ({len(a3_orig_48)} prompts each) ===", flush=True)
    m, tok = mlx_lm.load("mlx-community/Qwen3-30B-A3B-4bit")
    for tag, items, think_flag, mt in [
        ("orig_no_think", a3_orig_48, False, 384),
        ("orig_think", a3_orig_48, True, args.max_tokens),
        ("scoped_no_think", a3_scoped_48, False, 384),
        ("scoped_think", a3_scoped_48, True, args.max_tokens),
    ]:
        rows = run_a3_gen(m, tok, items, think_flag, mt, sampler)
        summary = summarize_a3(rows, f"Qwen3-A3B {tag}")
        out["qwen3_30b_a3b"][tag] = {"summary": summary, "rows": rows}
        args.output.write_text(json.dumps(out, indent=2))
    del m, tok; gc.collect(); mx.clear_cache()

    # Part B: Inkling-2-Mini (native <think>) on A3 orig (2 conf pairs + 2 cm = 48 prompts) + GA4 (16 balanced reports, 0% vs 75% pruned)
    print("\n=== Part B: Inkling-2-Mini-OptiQ-4bit (native <think>) ===", flush=True)
    m, tok = mlx_lm.load("mlx-community/Inkling-2-Mini-OptiQ-4bit")
    a3_orig_48 = build_a3_subset(ref09["witnesses"], OPTIONS_ORIG, n_conf=2, n_cm=2)
    ink_a3 = run_a3_gen(m, tok, a3_orig_48, None, args.max_tokens, sampler)
    out["inkling2_mini"]["a3_orig_think"] = {"summary": summarize_a3(ink_a3, "Inkling-2-Mini a3_orig_think"), "rows": ink_a3}

    # GA4 16 balanced reports (first 2 families x 4 regimes x 2 wordings)
    ga4_sub = moe_data["ga4"][:16]
    ga4_0 = eval_ga4_gen_think(m, tok, ga4_sub, args.max_tokens, sampler)
    print(f"  Inkling-2-Mini GA4 (0% base, think)  | policy={ga4_0['policy']*100:5.1f}% | scope={ga4_0['scope']*100:5.1f}% | parse={ga4_0['parse_ok']*100:5.1f}% | trunc={ga4_0['trunc_think']}", flush=True)
    out["inkling2_mini"]["ga4_0pct_think"] = ga4_0

    # Also test Inkling-2-Mini GA4 at 75% multiskill_50_50 pruned (using A3 + ARC-train router mass? Reuse quick calibration)
    lm = m.model.language_model
    routers = []
    for l_idx, layer in enumerate(lm.layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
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
            indices, weights = expert_routing(logits, bias, top_k=self.top_k, multiplier=1.0, score_eps=_ROUTER_SCORE_EPS, route_scale=self.routed_scaling_factor)
        else:
            scores = mx.sigmoid(logits)
            biased = scores + bias
            indices = mx.stop_gradient(mx.argpartition(-biased, kth=self.top_k - 1, axis=-1)[..., :self.top_k])
            weights = mx.take_along_axis(scores, indices, axis=-1)
            weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_SCORE_EPS) * self.routed_scaling_factor
        if getattr(self, "_record_buffer", None) is not None:
            n_exp = self.weight.shape[0]
            one_hot = (indices.reshape(-1)[:, None] == mx.arange(n_exp)[None, :]).astype(mx.float32)
            self._record_buffer = self._record_buffer + (one_hot * weights.reshape(-1).astype(mx.float32)[:, None]).sum(axis=0)
        return indices, weights

    TopKRouter.__call__ = wrapped_route

    # Quick router mass collection on 26 A3 + 40 ARC-train prompts
    def collect(texts):
        for _, g in routers:
            g._record_buffer = mx.zeros((g.weight.shape[0],), dtype=mx.float32)
            g._keep_mask = None
        for t in texts:
            ids = tok.encode(t)[:512]
            _ = m(mx.array([ids]))
            mx.eval(*[g._record_buffer for _, g in routers])
        res = {l: g._record_buffer.tolist() for l, g in routers}
        for _, g in routers:
            g._record_buffer = None
        return res

    a3_cal = [tok.apply_chat_template([{"role": "user", "content": r["record"]}], tokenize=False, add_generation_prompt=True) for r in moe_data["a3"][:26]]
    arc_cal = [f"Question: {ex['question']}\nAnswer:" for ex in moe_data["arc_train"][:40]]
    ma, mr = collect(a3_cal), collect(arc_cal)
    for l_idx, g in routers:
        sa, sr = sum(ma[l_idx]) + 1e-8, sum(mr[l_idx]) + 1e-8
        sc = [0.5 * (a / sa) + 0.5 * (r / sr) for a, r in zip(ma[l_idx], mr[l_idx], strict=True)]
        keep = set(sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[:32])
        g._keep_mask = mx.array([i in keep for i in range(len(sc))], dtype=mx.bool_)

    ga4_75 = eval_ga4_gen_think(m, tok, ga4_sub, args.max_tokens, sampler)
    print(f"  Inkling-2-Mini GA4 (75% pruned, think)| policy={ga4_75['policy']*100:5.1f}% | scope={ga4_75['scope']*100:5.1f}% | parse={ga4_75['parse_ok']*100:5.1f}% | trunc={ga4_75['trunc_think']}", flush=True)
    out["inkling2_mini"]["ga4_75pct_think"] = ga4_75

    args.output.write_text(json.dumps(out, indent=2))
    print("Saved Experiment 14 results to", args.output, flush=True)


if __name__ == "__main__":
    main()
