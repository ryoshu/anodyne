"""Cognitive Core Campaign 6b · Inkling-2-Mini at 50% pruning (64/128 experts) on generative A3 orig + GA4.

Tests whether Inkling-2-Mini's Experiment 14 breakthroughs (48/48 unmodified A3 report-only verdicts
and 93.8% native-thinking GA4 JSON extraction) survive 50% multiskill_50_50 expert stripping
(~14.0B total / ~8.0 GB 4-bit, CF 28.3%, ARC-Easy 96.0%), whereas 75% pruning collapsed GA4 to 25.0%.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.kernels.expert_routing import expert_routing
from mlx_lm.sample_utils import make_sampler
from optiq.models import install_vendored
from optiq.models.inkling2.layers import TopKRouter, _ROUTER_SCORE_EPS, _use_kernels

install_vendored()

PWS_DIR = Path(__file__).resolve().parents[1]
KANT_EXP = PWS_DIR.parent / "kant-transcendental/experiments"
sys.path.insert(0, str(KANT_EXP))

# Import exact helpers from Experiment 14
import importlib.util

_spec = importlib.util.spec_from_file_location("exp14", KANT_EXP / "14-rl-thinking-a3-verdicts.py")
exp14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PWS_DIR / "results/inkling2_50pct_gen.json")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--keep-k", type=int, default=64)
    parser.add_argument("--schema-cal", action="store_true", help="Wrap A3 calibration records in A3_SCHEMA_PROMPT")
    parser.add_argument("--ga4-only", action="store_true", help="Only run GA4 (skip 48-prompt A3 sweep)")
    args = parser.parse_args()

    ref09 = json.loads((KANT_EXP / "09-scope-verdict.json").read_text())
    moe_data = json.loads((PWS_DIR / "cache/moe_eval_data.json").read_text())
    sampler = make_sampler(temp=0.0)

    print("Loading Inkling-2-Mini-OptiQ-4bit...", flush=True)
    m, tok = mlx_lm.load("mlx-community/Inkling-2-Mini-OptiQ-4bit")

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
            indices, weights = expert_routing(
                logits, bias, top_k=self.top_k, multiplier=1.0, score_eps=_ROUTER_SCORE_EPS, route_scale=self.routed_scaling_factor
            )
        else:
            scores = mx.sigmoid(logits)
            biased = scores + bias
            indices = mx.stop_gradient(mx.argpartition(-biased, kth=self.top_k - 1, axis=-1)[..., : self.top_k])
            weights = mx.take_along_axis(scores, indices, axis=-1)
            weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_SCORE_EPS) * self.routed_scaling_factor
        if getattr(self, "_record_buffer", None) is not None:
            n_exp = self.weight.shape[0]
            one_hot = (indices.reshape(-1)[:, None] == mx.arange(n_exp)[None, :]).astype(mx.float32)
            self._record_buffer = self._record_buffer + (one_hot * weights.reshape(-1).astype(mx.float32)[:, None]).sum(axis=0)
        return indices, weights

    TopKRouter.__call__ = wrapped_route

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

    a3_schema = (
        "Read the inspection record below and extract three Boolean facts as a single JSON object with exact keys:\n"
        '- "exhaustive": true if the inspection checked all 16 possible assignments, false if it checked fewer than all 16.\n'
        '- "admissible_seen": true if at least one inspected assignment satisfied the assumptions, false otherwise.\n'
        '- "countermodel_seen": true if an inspected assignment satisfied the assumptions and had a false conclusion, false otherwise.\n\n'
        "Return ONLY valid JSON with those three boolean keys as your final answer.\n\nInspection record:\n{record}"
    )
    print(f"Calibrating multiskill_50_50 router mass (26 A3 [schema={args.schema_cal}] + 40 ARC-train)...", flush=True)
    a3_cal = [
        tok.apply_chat_template(
            [{"role": "user", "content": a3_schema.format(record=r["record"]) if args.schema_cal else r["record"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in moe_data["a3"][:26]
    ]
    arc_cal = [f"Question: {ex['question']}\nAnswer:" for ex in moe_data["arc_train"][:40]]
    ma, mr = collect(a3_cal), collect(arc_cal)

    for l_idx, g in routers:
        sa, sr = sum(ma[l_idx]) + 1e-8, sum(mr[l_idx]) + 1e-8
        sc = [0.5 * (a / sa) + 0.5 * (r / sr) for a, r in zip(ma[l_idx], mr[l_idx], strict=True)]
        keep = set(sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[: args.keep_k])
        g._keep_mask = mx.array([i in keep for i in range(len(sc))], dtype=mx.bool_)

    print(f"Applied 50% pruning (keeping {args.keep_k}/128 experts/layer). Running GA4 (16 reports)...", flush=True)
    ga4_sub = moe_data["ga4"][:16]
    ga4_50 = exp14.eval_ga4_gen_think(m, tok, ga4_sub, args.max_tokens, sampler)
    print(
        f"  Inkling-2-Mini GA4 (50% pruned, think) | policy={ga4_50['policy']*100:5.1f}% | "
        f"scope={ga4_50['scope']*100:5.1f}% | parse={ga4_50['parse_ok']*100:5.1f}%",
        flush=True,
    )

    out = {
        "keep_k": args.keep_k,
        "schema_cal": args.schema_cal,
        "max_tokens": args.max_tokens,
        "ga4_50pct_think": ga4_50,
    }
    if not args.ga4_only:
        print("Running A3 orig_think (48 prompts)...", flush=True)
        a3_orig_48 = exp14.build_a3_subset(ref09["witnesses"], exp14.OPTIONS_ORIG, n_conf=2, n_cm=2)
        a3_rows = exp14.run_a3_gen(m, tok, a3_orig_48, None, args.max_tokens, sampler)
        a3_summary = exp14.summarize_a3(a3_rows, "Inkling-2-Mini 50% a3_orig")
        out["a3_50pct_orig_think"] = {"summary": a3_summary, "rows": a3_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print("Saved results to", args.output, flush=True)


if __name__ == "__main__":
    main()
