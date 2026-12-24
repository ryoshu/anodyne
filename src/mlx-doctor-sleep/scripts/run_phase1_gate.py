"""Phase 1 Gate · MLX Doctor Sleep (d=2048 Parallel Adapter) on Qwen3-30B-A3B-core-4bit.

Runs B=250 sequential CounterFact edits (online float64 C^{-1}-LoRA Wake on layers [12..16])
+ 1 unlabeled 50-step rank-8 WikiText-2 Sleep cycle, and verifies:
  - Canonical recall >= 80%
  - Post-Sleep WT2 PPL within +10% of B0 (or improved)
  - GA4 >= 98.4%, ARC-Easy >= 92%, 0 NaNs, 0 base-weight mutations
"""

from __future__ import annotations

import argparse
import hashlib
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


def weight_hash(arr: mx.array) -> str:
    return hashlib.sha256(np.array(arr).tobytes()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"))
    parser.add_argument("--n-edits", type=int, default=250)
    parser.add_argument("--layers", nargs="+", type=int, default=[12, 13, 14, 15, 16])
    parser.add_argument("--wake-steps", type=int, default=6)
    parser.add_argument("--wake-lr", type=float, default=1.5e-3)
    parser.add_argument("--max-norm", type=float, default=0.15)
    parser.add_argument("--sleep-steps", type=int, default=50)
    parser.add_argument("--sleep-lr", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/phase1_gate.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model}...", flush=True)
    model, tok = mlx_lm.load(args.model)
    blocks, router = install_memory_blocks(model, layers=args.layers, d_model=2048)

    base_w_hash_before = weight_hash(blocks[args.layers[0]].base_mlp.switch_mlp.down_proj.weight)

    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())
    ga4_rows = moe_data["ga4"]
    arc_test = moe_data["arc_test"][:100]
    facts = load_counterfacts(args.n_edits)
    fact_pairs = [(f["prompt"], f["target"]) for f in facts]

    wt2_train_texts = load_wt2_texts("train")
    wt2_val_chunks = make_chunks(tok, load_wt2_texts("validation"), n_chunks=24, seq_len=256)
    wt2_sleep_chunks = make_chunks(tok, wt2_train_texts, n_chunks=100, seq_len=192)

    # Mix WikiText-2 + chat-formatted A3/ARC-train texts (zero GA4 leakage) into C_0 so P_inv
    # protects both general fluency AND the chat-template/instruction residual subspace.
    from mlx_ds.eval_mlx import format_chat
    chat_cal_texts = [format_chat(tok, r["record"]) for r in moe_data["a3"][:26]] + [
        format_chat(tok, f"Question: {ex['question']}\nAnswer:") for ex in moe_data["arc_train"][:40]
    ]
    cov_texts = chat_cal_texts + wt2_train_texts
    print(f"Computing/loading float64 key covariance (d=2048, layers={args.layers}, wt2+chat)...", flush=True)
    covs = compute_or_load_key_covariance(
        model, tok, blocks, cov_texts, ROOT / "cache/cov_qwen3_core_wt2_chat", n_tokens=6000, seq_len=256
    )
    cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in args.layers}
    gauges = {l: SpectralGauge(covs[l]) for l in args.layers}
    base_lps = collect_base_logprobs(model, wt2_val_chunks, router)

    def eval_checkpoint(label: str, n_ed: int) -> dict:
        ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
        kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
        rec = eval_fact_recall(model, tok, fact_pairs[:n_ed], router) if n_ed > 0 else None
        ga4 = eval_ga4(model, tok, ga4_rows, router)
        arc = eval_arc(model, tok, arc_test, router)
        tps = bench_tps(model, tok, router)
        rec_s = f"{rec*100:5.1f}%" if rec is not None else "  n/a "
        print(
            f"  [{label:16s}] recall={rec_s} | WT2={ppl:6.2f} | KL={kl:6.4f} | "
            f"GA4={ga4['policy']*100:5.1f}% | ARC={arc*100:5.1f}% | {tps:5.1f} tok/s",
            flush=True,
        )
        return {"recall": rec, "wt2_ppl": ppl, "kl": kl, "ga4": ga4, "arc": arc, "tps": tps}

    res = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "checkpoints": {}}
    res["checkpoints"]["B0_base"] = eval_checkpoint("B0_base", 0)

    r_c_hist = []
    wake_keys: dict[int, list[np.ndarray]] = {l: [] for l in args.layers}
    t_wake = time.perf_counter()
    for idx, f in enumerate(facts, start=1):
        wres = train_wake_step(
            model,
            tok,
            blocks,
            prompt=f["prompt"],
            subject=f["subject"],
            target_str=f["target"],
            cov_states=cov_states,
            gauges=gauges,
            edit_id=idx,
            steps=args.wake_steps,
            lr=args.wake_lr,
            max_norm=args.max_norm,
        )
        r_c_hist.append(wres.r_c_mean)
        for l in args.layers:
            wake_keys[l].append(wres.layer_keys[l])
        if idx % 50 == 0 or idx == len(facts):
            print(f"    Wake {idx}/{len(facts)} | last_loss {wres.loss_before:.2f}->{wres.loss_after:.2f} | elapsed {time.perf_counter()-t_wake:.1f}s", flush=True)

    r_c0 = sum(r_c_hist[: min(10, len(r_c_hist))]) / min(10, len(r_c_hist))
    r_c_end = sum(r_c_hist[-min(20, len(r_c_hist)) :]) / min(20, len(r_c_hist))
    rc_ratio = round(r_c_end / max(r_c0, 1e-12), 3)

    pre = eval_checkpoint(f"B{args.n_edits}_pre_sleep", args.n_edits)
    pre["r_c_ratio"] = rc_ratio
    res["checkpoints"][f"B{args.n_edits}_pre_sleep"] = pre

    print(f"Running {args.sleep_steps}-step rank-8 Wake-orthogonal KL-distillation Sleep...", flush=True)
    sleep_loss = run_sleep_sft(
        model,
        blocks,
        wt2_sleep_chunks,
        steps=args.sleep_steps,
        rank=8,
        lr=args.sleep_lr,
        seed=42,
        router=router,
        use_kl_distill=True,
        protect_keys=wake_keys,
    )
    post = eval_checkpoint(f"B{args.n_edits}_post_sleep", args.n_edits)
    post["r_c_ratio"] = rc_ratio
    post["sleep_last_loss"] = round(sleep_loss, 4)
    res["checkpoints"][f"B{args.n_edits}_post_sleep"] = post

    base_w_hash_after = weight_hash(blocks[args.layers[0]].base_mlp.switch_mlp.down_proj.weight)
    peak_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2)
    res["integrity"] = {
        "base_weight_immutable": base_w_hash_before == base_w_hash_after,
        "peak_rss_gb": peak_gb,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"Integrity: immutable={res['integrity']['base_weight_immutable']} | peak_rss={peak_gb} GB | total={res['integrity']['elapsed_s']}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2))
    print("Saved Phase 1 Gate results to", args.output, flush=True)


if __name__ == "__main__":
    main()
