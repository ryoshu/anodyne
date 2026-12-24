"""Cognitive Core Campaign 4b · Layer-Adaptive Expert Pruning & Physical MLX Export (Qwen3-30B-A3B-4bit).

1. Compares uniform vs. layer-adaptive (global-threshold) multiskill_50_50 expert pruning
   at avg K = 64 (50%), 48 (62.5%), 40 (68.75%), and 32 (75%) on CounterFact, GA4, and ARC-Easy.
2. Physically slices the sharpest stock-mlx_lm-loadable core (smallest uniform K in {40, 48, 64}
   holding GA4 >= 96% and ARC >= 90%) to a standalone 4-bit MLX checkpoint with zero hooks,
   then reloads it fresh with stock mlx_lm.load() to verify disk size, tok/s, CF, GA4, and ARC.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock
from mlx_lm.sample_utils import make_sampler

from run_moe_expert_stripping import (
    A3_SCHEMA_PROMPT,
    collect_router_mass,
    eval_arc,
    eval_cf_recall,
    eval_ga4,
    format_chat,
    install_moe_wrappers,
    set_expert_masks,
)

PWS_DIR = Path(__file__).resolve().parents[1]
SNAP_ROOT = Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots"


def multiskill_scores(mass_a3: dict[int, list[float]], mass_arc: dict[int, list[float]]) -> dict[int, list[float]]:
    out = {}
    for l_idx in sorted(mass_a3):
        a = mass_a3[l_idx]
        r = mass_arc[l_idx]
        sa = sum(a) + 1e-8
        sr = sum(r) + 1e-8
        out[l_idx] = [0.5 * (x / sa) + 0.5 * (y / sr) for x, y in zip(a, r, strict=True)]
    return out


def make_uniform_keep(scores: dict[int, list[float]], k: int) -> dict[int, list[int]]:
    return {
        l_idx: sorted(sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[:k])
        for l_idx, sc in scores.items()
    }


def make_adaptive_keep(scores: dict[int, list[float]], avg_k: int, min_k: int = 16) -> dict[int, list[int]]:
    """Global-score-threshold allocation across layers keeping total_experts == n_layers * avg_k."""
    layers = sorted(scores)
    n_layers = len(layers)
    total_budget = n_layers * avg_k

    # Always reserve top min_k per layer, then allocate remaining budget globally by highest score
    keep = {}
    pool = []
    for l_idx in layers:
        sc = scores[l_idx]
        ranked = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
        keep[l_idx] = set(ranked[:min_k])
        for i in ranked[min_k:]:
            pool.append((sc[i], l_idx, i))
    pool.sort(key=lambda t: t[0], reverse=True)
    rem = total_budget - n_layers * min_k
    for _, l_idx, i in pool[:rem]:
        keep[l_idx].add(i)
    return {l_idx: sorted(keep[l_idx]) for l_idx in layers}


def keep_to_masks(keep: dict[int, list[int]], n_exp: int = 128) -> dict[int, mx.array]:
    return {
        l_idx: mx.array([i in set(idxs) for i in range(n_exp)], dtype=mx.bool_)
        for l_idx, idxs in keep.items()
    }


def layer_stats(keep: dict[int, list[int]]) -> dict:
    ks = [len(keep[l]) for l in sorted(keep)]
    n = len(ks)
    return {
        "avg_k": round(sum(ks) / n, 2),
        "min_k": min(ks),
        "max_k": max(ks),
        "early_0_15": round(sum(ks[:16]) / 16, 1),
        "mid_16_31": round(sum(ks[16:32]) / 16, 1),
        "late_32_47": round(sum(ks[32:]) / 16, 1),
        "per_layer_k": ks,
    }


def export_sliced_mlx(snap_dir: Path, export_dir: Path, keep: dict[int, list[int]], k: int):
    """Physically slice 4-bit safetensors along expert axis 0 (zero re-quantization)."""
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-weight files (tokenizer, etc.)
    for p in snap_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            if p.name == "config.json":
                cfg = json.loads(p.read_text())
                cfg["num_experts"] = k
                (export_dir / "config.json").write_text(json.dumps(cfg, indent=2))
            else:
                shutil.copy2(p, export_dir / p.name)

    idx = json.loads((snap_dir / "model.safetensors.index.json").read_text())
    by_shard: dict[str, list[str]] = {}
    for wname, shard in idx["weight_map"].items():
        by_shard.setdefault(shard, []).append(wname)

    keep_mx = {l_idx: mx.array(idxs, dtype=mx.int32) for l_idx, idxs in keep.items()}
    new_weight_map = {}
    total_bytes = 0

    for shard_name in sorted(by_shard):
        tensors = mx.load(str(snap_dir / shard_name))
        out_tensors = {}
        for wname in by_shard[shard_name]:
            t = tensors[wname]
            # Check if this is an expert-indexed tensor: model.layers.{L}.mlp.(gate|switch_mlp)...
            parts = wname.split(".")
            if len(parts) >= 5 and parts[0] == "model" and parts[1] == "layers" and parts[3] == "mlp" and parts[4] in ("gate", "switch_mlp"):
                l_idx = int(parts[2])
                t = mx.take(t, keep_mx[l_idx], axis=0)
            out_tensors[wname] = t
            new_weight_map[wname] = shard_name
        out_path = export_dir / shard_name
        mx.save_safetensors(str(out_path), out_tensors)
        total_bytes += out_path.stat().st_size
        del tensors, out_tensors
        gc.collect()
        mx.clear_cache()

    (export_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, indent=2)
    )
    return total_bytes


def bench_tps(model, tok, prompt: str, max_tokens: int = 128) -> float:
    chat = format_chat(tok, prompt)
    sampler = make_sampler(temp=0.0)
    # Warmup
    _ = mlx_lm.generate(model, tok, prompt=chat, max_tokens=16, sampler=sampler, verbose=False)
    t0 = time.perf_counter()
    out = mlx_lm.generate(model, tok, prompt=chat, max_tokens=max_tokens, sampler=sampler, verbose=False)
    dt = time.perf_counter() - t0
    n_tok = len(tok.encode(out))
    return round(n_tok / dt, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PWS_DIR / "cache/moe_eval_data.json")
    parser.add_argument("--output", type=Path, default=PWS_DIR / "results/qwen3_adaptive_export.json")
    parser.add_argument("--export-dir", type=Path, default=PWS_DIR / "cache/qwen3-30b-a3b-core-4bit")
    args = parser.parse_args()

    data = json.loads(args.data.read_text())
    ga4_rows = data["ga4"]
    arc_test = data["arc_test"][:100]

    print("Loading Qwen3-30B-A3B-4bit...", flush=True)
    model, tok = mlx_lm.load("mlx-community/Qwen3-30B-A3B-4bit")
    moe_layers, orig_call = install_moe_wrappers(model)

    print("Selecting 60 baseline-recalled CounterFact facts...", flush=True)
    cf_rows = []
    for item in data["cf"]:
        if eval_cf_recall(model, tok, [item])[0]:
            cf_rows.append(item)
            if len(cf_rows) >= 60:
                break
    print(f"Selected {len(cf_rows)} baseline-recalled CounterFact facts.", flush=True)

    a3_cal = [format_chat(tok, A3_SCHEMA_PROMPT.format(record=r["record"])) for r in data["a3"]]
    arc_cal = [f"Question: {ex['question']}\nAnswer:" for ex in data["arc_train"][:100]]
    print("Collecting router mass on A3 + ARC-train...", flush=True)
    mass_a3 = collect_router_mass(model, tok, moe_layers, a3_cal)
    mass_arc = collect_router_mass(model, tok, moe_layers, arc_cal)
    scores = multiskill_scores(mass_a3, mass_arc)

    results = {"sweep": {}, "export": {}}
    candidates = [
        ("uniform_k64_50pct", make_uniform_keep(scores, 64), 64),
        ("uniform_k48_62.5pct", make_uniform_keep(scores, 48), 48),
        ("adaptive_k48_62.5pct", make_adaptive_keep(scores, 48, min_k=16), None),
        ("uniform_k40_68.75pct", make_uniform_keep(scores, 40), 40),
        ("adaptive_k40_68.75pct", make_adaptive_keep(scores, 40, min_k=16), None),
        ("uniform_k32_75pct", make_uniform_keep(scores, 32), 32),
        ("adaptive_k32_75pct", make_adaptive_keep(scores, 32, min_k=16), None),
    ]

    best_uniform = None  # (k, tag, keep, metrics)
    for tag, keep, uniform_k in candidates:
        set_expert_masks(moe_layers, keep_to_masks(keep))
        cf_acc = round(sum(eval_cf_recall(model, tok, cf_rows)) / len(cf_rows), 4)
        ga4 = eval_ga4(model, tok, ga4_rows)
        arc_acc = round(eval_arc(model, tok, arc_test), 4)
        st = layer_stats(keep)
        row = {"stats": st, "cf_acc": cf_acc, "ga4": ga4, "arc_acc": arc_acc}
        results["sweep"][tag] = row
        print(
            f"  {tag:24s} | k={st['avg_k']:4.1f} [{st['min_k']:2d}..{st['max_k']:3d}] "
            f"(E/M/L {st['early_0_15']}/{st['mid_16_31']}/{st['late_32_47']}) | "
            f"CF={cf_acc*100:5.1f}% | GA4={ga4['ga4_policy']*100:5.1f}% | ARC={arc_acc*100:5.1f}%",
            flush=True,
        )
        if uniform_k is not None and ga4["ga4_policy"] >= 0.96 and arc_acc >= 0.90:
            if best_uniform is None or uniform_k < best_uniform[0]:
                best_uniform = (uniform_k, tag, keep, row)

    # Restore original call and free base model before physical export + fresh load
    Qwen3MoeSparseMoeBlock.__call__ = orig_call
    del model, tok
    gc.collect()
    mx.clear_cache()

    if best_uniform is None:
        best_uniform = (64, "uniform_k64_50pct", candidates[0][1], results["sweep"]["uniform_k64_50pct"])

    k_exp, tag_exp, keep_exp, _ = best_uniform
    snap_dir = sorted(SNAP_ROOT.iterdir())[-1]
    print(f"\nPhysically exporting {tag_exp} (K={k_exp}/128) to {args.export_dir}...", flush=True)
    t0 = time.perf_counter()
    nbytes = export_sliced_mlx(snap_dir, args.export_dir, keep_exp, k_exp)
    export_s = round(time.perf_counter() - t0, 1)
    disk_gb = round(nbytes / (1024**3), 2)
    print(f"Exported {disk_gb} GB in {export_s}s. Reloading fresh with stock mlx_lm.load()...", flush=True)

    m2, tok2 = mlx_lm.load(str(args.export_dir))
    cf2 = round(sum(eval_cf_recall(m2, tok2, cf_rows)) / len(cf_rows), 4)
    ga4_2 = eval_ga4(m2, tok2, ga4_rows)
    arc2 = round(eval_arc(m2, tok2, arc_test), 4)
    tps2 = bench_tps(m2, tok2, "Explain why a single passing unit test cannot prove universal correctness across all inputs.")
    results["export"] = {
        "selected_tag": tag_exp,
        "num_experts": k_exp,
        "export_dir": str(args.export_dir),
        "weights_gb": disk_gb,
        "export_seconds": export_s,
        "cf_acc": cf2,
        "ga4": ga4_2,
        "arc_acc": arc2,
        "decode_tps": tps2,
    }
    print(
        f"  STANDALONE VERIFIED ({tag_exp}, {disk_gb} GB, {tps2} tok/s) | "
        f"CF={cf2*100:5.1f}% | GA4={ga4_2['ga4_policy']*100:5.1f}% | ARC={arc2*100:5.1f}%",
        flush=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print("Saved results to", args.output, flush=True)


if __name__ == "__main__":
    main()
