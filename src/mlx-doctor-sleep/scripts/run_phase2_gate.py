"""Phase 2 Gate · Capacity-Gated Routed Neurogenesis vs. Active LRU vs. Fixed Buffer in MLX.

Runs B=500 sequential CounterFact edits on Qwen3-30B-A3B-core-4bit (8.4 GB, d=2048, L=[12..16]):
  1. fixed_buffer: single active buffer (shows d=2048 saturation)
  2. lru_active_trace (K=150): bounded rolling memory with guarded SM downdating + trace subtraction
  3. routed_neurogenesis (KL >= 0.15 thermostat): freezes rank-128 SVD-LoRA tiers (~5.2 MB each),
     persists to .safetensors, verifies prompt-locked KV-cache routing, general-text abstention,
     multi-era recall, GA4, ARC-Easy, and tok/s.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from mlx_ds import (  # noqa: E402
    Float64CovarianceState,
    LRUQueue,
    Rank1TraceStore,
    SpectralGauge,
    compute_or_load_key_covariance,
    install_memory_blocks,
    run_sleep_sft,
    train_wake_step,
)
from mlx_ds.eval_mlx import (  # noqa: E402
    bench_tps,
    collect_base_logprobs,
    eval_arc,
    eval_fact_recall,
    eval_ga4,
    eval_kl_vs_base,
    eval_ppl,
    format_chat,
)
from mlx_ds.neurogenesis import (  # noqa: E402
    batched_lru_evict,
    freeze_active_to_tier,
    save_tiers,
)


def load_wt2_texts(split: str) -> list[str]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return [r["text"] for r in ds if r["text"].strip()]


def make_chunks(tok, texts: list[str], n_chunks: int, seq_len: int) -> list[list[int]]:
    ids = tok.encode("\n\n".join(texts), add_special_tokens=False)
    chunks = []
    for i in range(0, len(ids) - seq_len, seq_len):
        chunks.append(ids[i : i + seq_len])
        if len(chunks) >= n_chunks:
            break
    return chunks


def load_counterfacts(n: int) -> list[dict]:
    ds = load_dataset("azhx/counterfact", split="train")
    out = []
    for row in ds:
        rr = row["requested_rewrite"]
        subj = rr["subject"]
        prompt = rr["prompt"].format(subj)
        target_new = rr["target_new"]["str"]
        if not subj or not target_new or subj not in prompt:
            continue
        out.append({"case_id": int(row["case_id"]), "subject": subj, "prompt": prompt, "target": target_new})
        if len(out) >= n:
            break
    return out


def reset_engine(blocks, cov_states, router):
    for l, blk in blocks.items():
        blk.active_delta = mx.zeros((blk.d_model, blk.d_model), dtype=mx.float16)
        mx.eval(blk.active_delta)
        cov_states[l].reset()
    router.tiers = []
    router.total_prefills = 0
    router.total_abstains = 0
    router.reset_prompt()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"))
    parser.add_argument("--n-edits", type=int, default=500)
    parser.add_argument("--layers", nargs="+", type=int, default=[12, 13, 14, 15, 16])
    parser.add_argument("--kl-threshold", type=float, default=0.12)
    parser.add_argument("--max-tier-edits", type=int, default=150)
    parser.add_argument("--lru-k", type=int, default=150)
    parser.add_argument("--lru-alpha", type=float, default=0.75)
    parser.add_argument("--tier-threshold", type=float, default=0.85)
    parser.add_argument("--cov-cache", type=Path, default=ROOT / "cache/cov_qwen3_core_wt2_chat")
    parser.add_argument("--tiers-dir", type=Path, default=ROOT / "cache/phase2_tiers")
    parser.add_argument("--modes", nargs="+", default=["fixed_buffer", "lru_active_trace", "routed_neurogenesis"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/phase2_gate.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model, tok = mlx_lm.load(args.model)
    blocks, router = install_memory_blocks(model, layers=args.layers, d_model=2048, tier_threshold=args.tier_threshold)

    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())
    ga4_rows = moe_data["ga4"]
    arc_test = moe_data["arc_test"][:100]
    facts = load_counterfacts(args.n_edits)
    fact_pairs = [(f["prompt"], f["target"]) for f in facts]

    wt2_train_texts = load_wt2_texts("train")
    wt2_val_chunks = make_chunks(tok, load_wt2_texts("validation"), n_chunks=20, seq_len=256)
    wt2_sleep_chunks = make_chunks(tok, wt2_train_texts, n_chunks=100, seq_len=192)

    chat_cal_texts = [format_chat(tok, r["record"]) for r in moe_data["a3"][:26]] + [
        format_chat(tok, f"Question: {ex['question']}\nAnswer:") for ex in moe_data["arc_train"][:40]
    ]
    from mlx_ds.covariance import compute_or_load_key_mean
    covs = compute_or_load_key_covariance(
        model, tok, blocks, chat_cal_texts + wt2_train_texts, args.cov_cache, n_tokens=6000, seq_len=256
    )
    router.key_mean = compute_or_load_key_mean(
        model, tok, blocks[args.layers[0]], wt2_train_texts, args.cov_cache / f"mean_layer_{args.layers[0]}.npy", n_tokens=4000, seq_len=256
    )
    cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in args.layers}
    gauges = {l: SpectralGauge(covs[l]) for l in args.layers}
    base_lps = collect_base_logprobs(model, wt2_val_chunks, router)

    results = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "modes": {}}
    if args.output.exists() and len(args.modes) < 3:
        prev = json.loads(args.output.read_text())
        results["modes"].update(prev.get("modes", {}))

    def eval_final(mode: str, active_slice: slice | None = None, evicted_slice: slice | None = None) -> dict:
        router.total_prefills = 0
        router.total_abstains = 0
        ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
        kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
        abstain_rate = round(router.total_abstains / max(router.total_prefills, 1), 4) if router.tiers else None

        ga4 = eval_ga4(model, tok, ga4_rows, router)
        arc = eval_arc(model, tok, arc_test, router)
        tps = bench_tps(model, tok, router)

        # Multi-era recall: 5 buckets of 100
        era_recalls = {}
        for start in range(0, args.n_edits, 100):
            end = min(start + 100, args.n_edits)
            era_recalls[f"{start}_{end}"] = eval_fact_recall(model, tok, fact_pairs[start:end], router)
        overall_recall = round(sum(era_recalls.values()) / len(era_recalls), 4)

        active_rec = eval_fact_recall(model, tok, fact_pairs[active_slice], router) if active_slice else None
        evicted_rec = eval_fact_recall(model, tok, fact_pairs[evicted_slice], router) if evicted_slice else None

        print(
            f"  [{mode:20s}] tiers={len(router.tiers)} | recall={overall_recall*100:5.1f}% "
            f"| WT2={ppl:6.2f} | KL={kl:6.4f} | abstain={abstain_rate} "
            f"| GA4={ga4['policy']*100:5.1f}% | ARC={arc*100:5.1f}% | {tps:5.1f} tok/s",
            flush=True,
        )
        return {
            "n_tiers": len(router.tiers),
            "overall_recall": overall_recall,
            "era_recalls": era_recalls,
            "active_window_recall": active_rec,
            "evicted_first50_recall": evicted_rec,
            "wt2_ppl": ppl,
            "kl": kl,
            "general_abstain": abstain_rate,
            "ga4": ga4,
            "arc": arc,
            "tps": tps,
        }

    if "fixed_buffer" in args.modes:
        # --- Mode 1: fixed_buffer (baseline saturation at B=500) ---
        print(f"\n=== Mode 1: fixed_buffer (B={args.n_edits}) ===", flush=True)
        reset_engine(blocks, cov_states, router)
        for idx, f in enumerate(facts, start=1):
            train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15)
            if idx % 100 == 0:
                print(f"  fixed_buffer {idx}/{args.n_edits}", flush=True)
        results["modes"]["fixed_buffer"] = eval_final("fixed_buffer")

    if "lru_active_trace" in args.modes:
        # --- Mode 2: lru_active_trace (K=150 rolling active window, damped alpha=0.75) ---
        print(f"\n=== Mode 2: lru_active_trace (K={args.lru_k}, alpha={args.lru_alpha}, B={args.n_edits}) ===", flush=True)
        reset_engine(blocks, cov_states, router)
        trace_store = Rank1TraceStore()
        lru = LRUQueue(capacity=args.lru_k)
        evict_skips = 0
        for idx, f in enumerate(facts, start=1):
            train_wake_step(
                model, tok, blocks, f["prompt"], f["subject"], f["target"], cov_states, gauges,
                edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15, trace_store=trace_store,
            )
            evicted = lru.touch(idx)
            if evicted:
                st = batched_lru_evict(blocks, cov_states, trace_store, evicted, alpha=args.lru_alpha)
                evict_skips += st.n_guard_skips
            if idx % 100 == 0:
                print(f"  lru_active_trace {idx}/{args.n_edits} (guard_skips={evict_skips})", flush=True)
        m2 = eval_final("lru_active_trace", active_slice=slice(args.n_edits - args.lru_k, args.n_edits), evicted_slice=slice(0, 50))
        m2["guard_skips"] = evict_skips
        results["modes"]["lru_active_trace"] = m2

    if "routed_neurogenesis" in args.modes:
        # --- Mode 3: routed_neurogenesis (KL>=0.12 or max 150 edits/tier, mean-centered tau=0.85) ---
        print(f"\n=== Mode 3: routed_neurogenesis (KL>={args.kl_threshold} or cap={args.max_tier_edits}, tau={args.tier_threshold}, B={args.n_edits}) ===", flush=True)
        reset_engine(blocks, cov_states, router)
        tier_entry_keys: list[np.ndarray] = []
        trigger_steps = []
        for idx, f in enumerate(facts, start=1):
            router.tiers_enabled = False  # Keep frozen tiers isolated while training active buffer
            wres = train_wake_step(
                model, tok, blocks, f["prompt"], f["subject"], f["target"], cov_states, gauges,
                edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15,
            )
            tier_entry_keys.append(wres.entry_key)
            if idx % 50 == 0 and idx < args.n_edits:
                kl_now = eval_kl_vs_base(model, wt2_val_chunks[:8], base_lps[:8], router)
                if kl_now >= args.kl_threshold or len(tier_entry_keys) >= args.max_tier_edits:
                    freeze_active_to_tier(blocks, cov_states, router, tier_entry_keys, rank=128)
                    tier_entry_keys = []
                    trigger_steps.append(idx)
                    print(f"    -> FROZE tier #{len(router.tiers)-1} at step {idx} (active_KL={kl_now:.4f})", flush=True)

        # Freeze final active buffer into a tier so all B=500 facts are persisted and cleanly routed
        if tier_entry_keys:
            freeze_active_to_tier(blocks, cov_states, router, tier_entry_keys, rank=128)
            trigger_steps.append(args.n_edits)

        router.tiers_enabled = True
        tier_bytes = save_tiers(router.tiers, args.tiers_dir)
        m3 = eval_final("routed_neurogenesis")
        m3["trigger_steps"] = trigger_steps
        m3["tiers_disk_mb"] = round(tier_bytes / (1024**2), 2)
        results["modes"]["routed_neurogenesis"] = m3

    results["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2)
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Phase 2 Gate results to {args.output} | peak_rss={results['peak_rss_gb']} GB | elapsed={results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
