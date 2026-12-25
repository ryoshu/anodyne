"""NW-1 Hardening Control · Paraphrased & Subject-Moved Multi-Hop Latent Composition.

Tests whether Qwen3-30B-A3B-4bit (16 GB)'s 68.3% latent 2-hop composition survives
syntactic paraphrasing where the Hop-2 prompt does NOT share the Hop-1 prefix:
  1. prefix_matched:          "The Eiffel Tower is located in the country of"
  2. subject_moved_mid:       "The country containing the Eiffel Tower is"
  3. subject_moved_question:  "Question: Which country is home to the Eiffel Tower? Country:"
  4. relation_rephrased:      "If you travel to the Eiffel Tower, you are in the nation of"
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
from mlx_ds.adapters import first_target_token_id  # noqa: E402
from mlx_ds.eval_mlx import collect_base_logprobs, eval_kl_vs_base, eval_ppl  # noqa: E402


def make_paraphrases(c: dict) -> dict[str, str]:
    s = c["subject"]
    # Lowercase leading "The " when embedded mid-sentence
    s_mid = "the " + s[4:] if s.startswith("The ") else s
    return {
        "prefix_matched": c["hop2_latent_prompt"],
        "subject_moved_mid": f"The country containing {s_mid} is",
        "subject_moved_question": f"Question: Which country is home to {s_mid}? Country:",
        "relation_rephrased": f"If you visit {s_mid}, you are in the country of",
    }


def next_token_id(model, tok, prompt: str) -> int:
    ids = tok.encode(prompt)
    logits = model(mx.array([ids]))[0, -1, :]
    mx.eval(logits)
    return int(mx.argmax(logits).item())


def eval_variants(model, tok, edit_chains: list[dict], router) -> dict:
    hop1_ok = []
    for c in edit_chains:
        router.pinned_tier_id = None
        pred = next_token_id(model, tok, c["hop1_prompt"])
        hop1_ok.append(pred == first_target_token_id(tok, c["new_city"]))

    n = len(edit_chains)
    n_h1 = sum(hop1_ok)
    variants = ["prefix_matched", "subject_moved_mid", "subject_moved_question", "relation_rephrased"]
    out = {"hop1_recall": round(n_h1 / max(n, 1), 4), "variants": {}}

    for v in variants:
        hit_new = 0
        hit_old = 0
        cond_new = 0
        for idx, c in enumerate(edit_chains):
            router.pinned_tier_id = None
            p = make_paraphrases(c)[v]
            pred = next_token_id(model, tok, p)
            is_new = (pred == first_target_token_id(tok, c["new_country"]))
            is_old = (pred == first_target_token_id(tok, c["old_country"]))
            hit_new += int(is_new)
            hit_old += int(is_old)
            if hop1_ok[idx]:
                cond_new += int(is_new)
        out["variants"][v] = {
            "new_acc": round(hit_new / max(n, 1), 4),
            "stale_old": round(hit_old / max(n, 1), 4),
            "cond_on_hop1_new": round(cond_new / max(n_h1, 1), 4),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/Qwen3-30B-A3B-4bit")
    parser.add_argument("--sleep-steps", type=int, default=30)
    parser.add_argument("--output", type=Path, default=ROOT / "results/nw1_paraphrase_control.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    suite = json.loads((ROOT / "cache/multihop_eval_v1.json").read_text())
    edit_chains = suite["edit_chains"]

    print(f"=== NW-1 Paraphrase Control: Loading {args.model} ===", flush=True)
    model, tok = mlx_lm.load(args.model)

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt2_train = [r["text"] for r in ds_tr if r["text"].strip()]
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_val_ids = tok.encode("\n\n".join(r["text"] for r in ds_va if r["text"].strip()), add_special_tokens=False)
    wt2_val_chunks = [wt2_val_ids[i : i + 256] for i in range(0, 16 * 256, 256)]
    wt2_tr_ids = tok.encode("\n\n".join(wt2_train[:400]), add_special_tokens=False)
    wt2_sleep_chunks = [wt2_tr_ids[i : i + 192] for i in range(0, 60 * 192, 192)]

    layers = [12, 13, 14, 15, 16]
    blocks, router = install_memory_blocks(model, layers=layers, d_model=2048, tier_threshold=0.85)
    covs = compute_or_load_key_covariance(
        model, tok, blocks, wt2_train, ROOT / "cache/cov_qwen3_unpruned_wt2_chat", n_tokens=6000, seq_len=256
    )
    cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}
    gauges = {l: SpectralGauge(covs[l]) for l in layers}

    base_ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
    base_lps = collect_base_logprobs(model, wt2_val_chunks, router)
    b0_eval = eval_variants(model, tok, edit_chains, router)
    print(f"B0 | WT2={base_ppl} | variants={json.dumps(b0_eval['variants'])}", flush=True)

    wake_keys = {l: [] for l in layers}
    for idx, c in enumerate(edit_chains, start=1):
        wres = train_wake_step(
            model, tok, blocks,
            prompt=c["hop1_prompt"], subject=c["subject"], target_str=c["new_city"],
            cov_states=cov_states, gauges=gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15,
        )
        for l in layers:
            wake_keys[l].append(wres.layer_keys[l])

    run_sleep_sft(
        model, blocks, wt2_sleep_chunks, steps=args.sleep_steps, rank=8, lr=1e-4,
        router=router, use_kl_distill=True, protect_keys=wake_keys,
    )
    post_ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
    post_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
    post_eval = eval_variants(model, tok, edit_chains, router)
    print(f"Post-Sleep | Hop1={post_eval['hop1_recall']*100:.1f}% | WT2={post_ppl} | KL={post_kl}", flush=True)
    for v, m in post_eval["variants"].items():
        print(f"  {v:24s} | new={m['new_acc']*100:5.1f}% (cond={m['cond_on_hop1_new']*100:5.1f}%) | stale_old={m['stale_old']*100:5.1f}%", flush=True)

    out = {
        "protocol": "NW-1 Paraphrase Control",
        "model": args.model,
        "n_edit": len(edit_chains),
        "b0": {"wt2_ppl": base_ppl, **b0_eval},
        "post_sleep": {"wt2_ppl": post_ppl, "kl_vs_b0": post_kl, **post_eval},
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"Saved {args.output} | elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
