"""Campaign 6c · Unified --schema-cal 50% Export & Full 4-Metric Parity for Inkling-2-Mini-OptiQ-4bit.

1. Calibrates a SINGLE unified multiskill_50_50 mask (K=64/128 experts/layer) with A3_SCHEMA_PROMPT
   + ARC-train router mass.
2. Physically slices all expert-indexed 4-bit OptiQ safetensors along axis 0 (zero re-quantization)
   to cache/inkling2-mini-core-4bit (~8 GB) and updates text_config.n_routed_experts = 64.
3. Reloads the standalone checkpoint fresh via stock mlx_lm.load() (ZERO hooks) and runs all four
   metrics on that exact single model: CounterFact (60), ARC-Easy (100), GA4 native-think (16),
   and unmodified A3 orig_think (48), plus disk size and tok/s.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import time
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
SNAP_ROOT = Path.home() / ".cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-OptiQ-4bit/snapshots"

_spec = importlib.util.spec_from_file_location("exp14", KANT_EXP / "14-rl-thinking-a3-verdicts.py")
exp14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp14)

A3_SCHEMA_PROMPT = (
    "Read the inspection record below and extract three Boolean facts as a single JSON object with exact keys:\n"
    '- "exhaustive": true if the inspection checked all 16 possible assignments, false if it checked fewer than all 16.\n'
    '- "admissible_seen": true if at least one inspected assignment satisfied the assumptions, false otherwise.\n'
    '- "countermodel_seen": true if an inspected assignment satisfied the assumptions and had a false conclusion, false otherwise.\n\n'
    "Return ONLY valid JSON with those three boolean keys as your final answer.\n\nInspection record:\n{record}"
)


def eval_cf_recall(model, tok, cf_items: list[dict]) -> list[bool]:
    out = []
    for item in cf_items:
        ids = tok.encode(item["prompt"])
        target_str = item["target_true"] if item["target_true"].startswith(" ") else " " + item["target_true"]
        t_ids = tok.encode(target_str, add_special_tokens=False) or tok.encode(item["target_true"], add_special_tokens=False)
        logits = model(mx.array([ids]))[0, -1, :]
        out.append(int(mx.argmax(logits).item()) == int(t_ids[0]))
    return out


def eval_arc(model, tok, arc_items: list[dict]) -> float:
    letters = ["A", "B", "C", "D"]
    letter_ids = mx.array([tok.encode(" " + l, add_special_tokens=False)[0] for l in letters])
    ok, total = 0, 0
    for ex in arc_items:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if len(labels) != 4 or ex["answerKey"] not in labels:
            continue
        ans_idx = labels.index(ex["answerKey"])
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        ids = tok.encode(f"Question: {ex['question']}\n{opts}\nAnswer:")
        logits = model(mx.array([ids]))[0, -1, :]
        ok += int(int(mx.argmax(logits[letter_ids]).item()) == ans_idx)
        total += 1
    return round(ok / max(total, 1), 4)


def bench_tps(model, tok, max_tokens: int = 128) -> float:
    chat = tok.apply_chat_template(
        [{"role": "user", "content": "Explain why a single passing unit test cannot prove universal correctness."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    sampler = make_sampler(temp=0.0)
    _ = mlx_lm.generate(model, tok, prompt=chat, max_tokens=16, sampler=sampler, verbose=False)
    t0 = time.perf_counter()
    out = mlx_lm.generate(model, tok, prompt=chat, max_tokens=max_tokens, sampler=sampler, verbose=False)
    dt = time.perf_counter() - t0
    return round(len(tok.encode(out)) / max(dt, 1e-6), 1)


def export_sliced_inkling2(snap_dir: Path, export_dir: Path, keep: dict[int, list[int]], k: int) -> int:
    """Physically slice 4-bit OptiQ safetensors along expert axis 0 (zero re-quantization)."""
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    for p in snap_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            if p.name == "config.json":
                cfg = json.loads(p.read_text())
                if "text_config" in cfg and "n_routed_experts" in cfg["text_config"]:
                    cfg["text_config"]["n_routed_experts"] = k
                if "n_routed_experts" in cfg:
                    cfg["n_routed_experts"] = k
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
            # model.language_model.layers.{L}.mlp.(gate|experts)...
            parts = wname.split(".")
            if (
                len(parts) >= 6
                and parts[0] == "model"
                and parts[1] == "language_model"
                and parts[2] == "layers"
                and parts[4] == "mlp"
                and parts[5] in ("gate", "experts")
                and t.ndim >= 1
                and t.shape[0] == 128
            ):
                l_idx = int(parts[3])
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-k", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--export-dir", type=Path, default=PWS_DIR / "cache/inkling2-mini-core-4bit")
    parser.add_argument("--output", type=Path, default=PWS_DIR / "results/inkling2_export_parity.json")
    args = parser.parse_args()

    ref09 = json.loads((KANT_EXP / "09-scope-verdict.json").read_text())
    moe_data = json.loads((PWS_DIR / "cache/moe_eval_data.json").read_text())
    sampler = make_sampler(temp=0.0)

    print("Loading base Inkling-2-Mini-OptiQ-4bit for CF selection & schema-cal routing...", flush=True)
    m, tok = mlx_lm.load("mlx-community/Inkling-2-Mini-OptiQ-4bit")

    cf_rows = []
    for item in moe_data["cf"]:
        if eval_cf_recall(m, tok, [item])[0]:
            cf_rows.append(item)
            if len(cf_rows) >= 60:
                break
    print(f"Selected {len(cf_rows)} baseline-recalled CounterFact facts.", flush=True)

    # Record router mass on 26 A3 (WITH A3_SCHEMA_PROMPT) + 40 ARC-train
    lm = m.model.language_model
    routers = []
    for l_idx, layer in enumerate(lm.layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if isinstance(gate, TopKRouter):
            routers.append((l_idx, gate))
            gate._record_buffer = None

    orig_route = TopKRouter.__call__

    def record_route(self, hidden_states: mx.array):
        indices, weights = orig_route(self, hidden_states)
        if getattr(self, "_record_buffer", None) is not None:
            n_exp = self.weight.shape[0]
            one_hot = (indices.reshape(-1)[:, None] == mx.arange(n_exp)[None, :]).astype(mx.float32)
            self._record_buffer = self._record_buffer + (one_hot * weights.reshape(-1).astype(mx.float32)[:, None]).sum(axis=0)
        return indices, weights

    TopKRouter.__call__ = record_route

    def collect(texts):
        for _, g in routers:
            g._record_buffer = mx.zeros((g.weight.shape[0],), dtype=mx.float32)
        for t in texts:
            ids = tok.encode(t)[:512]
            _ = m(mx.array([ids]))
            mx.eval(*[g._record_buffer for _, g in routers])
        res = {l: g._record_buffer.tolist() for l, g in routers}
        for _, g in routers:
            g._record_buffer = None
        return res

    a3_cal = [
        tok.apply_chat_template([{"role": "user", "content": A3_SCHEMA_PROMPT.format(record=r["record"])}], tokenize=False, add_generation_prompt=True)
        for r in moe_data["a3"][:26]
    ]
    arc_cal = [f"Question: {ex['question']}\nAnswer:" for ex in moe_data["arc_train"][:40]]
    print("Collecting unified --schema-cal multiskill_50_50 router mass...", flush=True)
    ma, mr = collect(a3_cal), collect(arc_cal)

    keep = {}
    for l_idx, _ in routers:
        sa, sr = sum(ma[l_idx]) + 1e-8, sum(mr[l_idx]) + 1e-8
        sc = [0.5 * (a / sa) + 0.5 * (r / sr) for a, r in zip(ma[l_idx], mr[l_idx], strict=True)]
        keep[l_idx] = sorted(sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[: args.keep_k])

    # Restore original router and unload base model
    TopKRouter.__call__ = orig_route
    del m, tok
    gc.collect()
    mx.clear_cache()

    snap_dir = sorted(SNAP_ROOT.iterdir())[-1]
    print(f"Physically slicing Inkling-2-Mini (K={args.keep_k}/128) to {args.export_dir}...", flush=True)
    t0 = time.perf_counter()
    nbytes = export_sliced_inkling2(snap_dir, args.export_dir, keep, args.keep_k)
    export_s = round(time.perf_counter() - t0, 1)
    disk_gb = round(nbytes / (1024**3), 2)
    print(f"Exported {disk_gb} GB in {export_s}s. Reloading fresh with stock mlx_lm.load() (ZERO hooks)...", flush=True)

    m2, tok2 = mlx_lm.load(str(args.export_dir))
    cf_acc = round(sum(eval_cf_recall(m2, tok2, cf_rows)) / len(cf_rows), 4)
    arc_acc = eval_arc(m2, tok2, moe_data["arc_test"][:100])
    tps = bench_tps(m2, tok2)
    print(f"  STANDALONE ({disk_gb} GB, {tps} tok/s) | CF={cf_acc*100:5.1f}% | ARC={arc_acc*100:5.1f}%", flush=True)

    ga4_sub = moe_data["ga4"][:16]
    ga4_res = exp14.eval_ga4_gen_think(m2, tok2, ga4_sub, args.max_tokens, sampler)
    print(
        f"  STANDALONE GA4 (16 reports, think) | policy={ga4_res['policy']*100:5.1f}% | "
        f"scope={ga4_res['scope']*100:5.1f}% | parse={ga4_res['parse_ok']*100:5.1f}%",
        flush=True,
    )

    a3_orig_48 = exp14.build_a3_subset(ref09["witnesses"], exp14.OPTIONS_ORIG, n_conf=2, n_cm=2)
    a3_rows = exp14.run_a3_gen(m2, tok2, a3_orig_48, None, args.max_tokens, sampler)
    a3_summary = exp14.summarize_a3(a3_rows, "Inkling-2-Mini 50% EXPORT A3")

    out = {
        "keep_k": args.keep_k,
        "export_dir": str(args.export_dir),
        "weights_gb": disk_gb,
        "export_seconds": export_s,
        "decode_tps": tps,
        "cf_acc": cf_acc,
        "arc_acc": arc_acc,
        "ga4": {k: v for k, v in ga4_res.items() if k != "rows"},
        "a3_orig_think": a3_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print("Saved Campaign 6c unified export parity results to", args.output, flush=True)


if __name__ == "__main__":
    main()
