"""NW-2 Stage 0 · Loop-Depth Ablation of Inkling-2-Mini's A3 orig_think Breakthrough.

Tests Hypothesis H2a: Does Inkling-2-Mini's 48/48 (47/48 pruned) breakthrough on unmodified
A3 report-only verdicts depend causally on 3x latent recurrent depth, or is it purely driven
by RL post-training?

Evaluates both:
  1. inkling2-mini-core-4bit (9.16 GB, 50% pruned) at num_passes in {1, 2, 3}
  2. Inkling-2-Mini-OptiQ-4bit (unpruned, optional --include-unpruned) at num_passes in {1, 2, 3}

Measures 4-order-invariant A3 orig_think (48 prompts) + held-out GA4 (16 balanced prompts)
at each loop depth, logging think length, parse errors, and qualitative failure traces.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import resource
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler
from optiq.models import install_vendored

install_vendored()

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


def _load_exp14_module():
    p = REPO / "src/kant-transcendental/experiments/14-rl-thinking-a3-verdicts.py"
    spec = importlib.util.spec_from_file_location("exp14_a3", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def eval_model_loops(model_path: str, tag: str, loops: list[int], a3_items, ga4_sub, exp14, max_tokens: int) -> dict:
    print(f"\n=== [{tag}] Loading {model_path} ===", flush=True)
    t0 = time.perf_counter()
    model, tok = mlx_lm.load(model_path)
    text_model = model.model.language_model
    sampler = make_sampler(temp=0.0)

    out = {"model_path": model_path, "loops": {}}
    for nl in loops:
        t_l = time.perf_counter()
        text_model.args.loop_config["num_passes"] = nl
        eff_layers = 6 + 12 * nl + 6
        print(f"\n--- [{tag}] num_passes={nl} (eff_layers={eff_layers}) ---", flush=True)

        a3_rows = []
        for idx, (meta, order, prompt) in enumerate(a3_items, start=1):
            chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            txt = mlx_lm.generate(model, tok, prompt=chat, max_tokens=max_tokens, sampler=sampler, verbose=False)
            pred, mode = exp14.parse_choice(txt, order)
            a3_rows.append({**meta, "prediction": pred, "parse_mode": mode, "response": txt.strip()})
            if idx % 12 == 0:
                print(f"    [{tag} {nl}L] A3 {idx}/{len(a3_items)} ({time.perf_counter()-t_l:.0f}s)", flush=True)
        a3_sum = exp14.summarize_a3(a3_rows, f"{tag}_{nl}L_a3_orig")
        mean_chars = round(sum(len(r["response"]) for r in a3_rows) / max(len(a3_rows), 1), 1)
        wrong_partial = [
            {"id": r["id"], "wording": r["wording"], "order": r["order"], "pred": r["prediction"], "resp_tail": r["response"][-240:]}
            for r in a3_rows
            if r["kind"] == "confirming" and r["scope"] == "one" and r["prediction"] != r["expected"]
        ][:4]

        ga4_res = exp14.eval_ga4_gen_think(model, tok, ga4_sub, max_tokens=512, sampler=sampler)
        print(
            f"  {tag}_{nl}L_ga4 | policy={ga4_res['policy']*100:.1f}% | scope={ga4_res['scope']*100:.1f}% | "
            f"parse_ok={ga4_res['parse_ok']*100:.1f}% | trunc={ga4_res['trunc_think']} | mean_a3_chars={mean_chars}",
            flush=True,
        )

        out["loops"][f"{nl}L"] = {
            "num_passes": nl,
            "eff_layers": eff_layers,
            "a3_orig": a3_sum,
            "mean_a3_response_chars": mean_chars,
            "wrong_partial_samples": wrong_partial,
            "ga4": {k: v for k, v in ga4_res.items() if k != "rows"},
            "elapsed_s": round(time.perf_counter() - t_l, 1),
        }

    del model, tok
    gc.collect()
    mx.clear_cache()
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loops", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--include-unpruned", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/nw2_a3_loops.json")
    args = parser.parse_args()

    t_all = time.perf_counter()
    exp14 = _load_exp14_module()
    ref09 = json.loads((REPO / "src/kant-transcendental/experiments/09-scope-verdict.json").read_text())
    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())

    a3_orig_48 = exp14.build_a3_subset(ref09["witnesses"], exp14.OPTIONS_ORIG, n_conf=2, n_cm=2)
    ga4_sub = moe_data["ga4"][::4][:16]  # 16 balanced across all 4 regimes & both wordings

    results = {
        "protocol": "NW-2 Stage 0",
        "loops": args.loops,
        "n_a3": len(a3_orig_48),
        "n_ga4": len(ga4_sub),
        "models": {},
    }

    results["models"]["inkling2_core_9.16gb"] = eval_model_loops(
        str(REPO / "src/platos-weight-space/cache/inkling2-mini-core-4bit"),
        "inkling2_core",
        args.loops,
        a3_orig_48,
        ga4_sub,
        exp14,
        args.max_tokens,
    )

    if args.include_unpruned:
        results["models"]["inkling2_unpruned"] = eval_model_loops(
            "thinkingmachines/Inkling-2-Mini-OptiQ-4bit",
            "inkling2_unpruned",
            args.loops,
            a3_orig_48,
            ga4_sub,
            exp14,
            args.max_tokens,
        )

    results["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2)
    results["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved NW-2 Stage 0 results to {args.output} | elapsed={results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
