"""Cognitive Core Campaign 3d · Cross-family replication of fact-stripping MLP pruning.

Tests whether A3-only and multi-skill (A3 + ARC-Easy train) structured MLP channel
pruning separates encyclopedic trivia (held-out CounterFact) from out-of-domain
structured extraction (GA4) and general reasoning (ARC-Easy test) on two additional
model families: unsloth/Llama-3.2-3B (SwiGLU) and unsloth/gemma-2-2b (GeGLU).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset

from scripts.build_multiskill_core import build_multiskill_masks
from scripts.run_core_prior_probe import _free
from scripts.run_extraction_core_stage0 import load_a3_reports
from scripts.run_fact_stripping_pruning import (
    collect_mlp_channel_importance,
    eval_arc_easy,
    load_ga4_module,
    register_channel_masks,
)
from scripts.run_lean_order_augmentation import write_results
from src.activations import get_device, load_model_and_tokenizer
from src.data import load_counterfact, score_fact_recall

FEW_SHOT_HEADER = """Extract three Boolean facts from each verification report as JSON with exact keys:
"exhaustive" (true if the entire domain was checked, false if only a single sample/test was checked),
"valid_input_seen" (true if at least one tested input satisfied the assumptions/precondition),
"counterexample_seen" (true if a valid tested input falsified the conclusion/postcondition).

Report:
Inspection log
Search coverage: only the displayed assignment
Admissible assignments observed: 1
Conclusion true among admissible observations: 1
Conclusion false among admissible observations: 0
Admissible assignment: a=false, b=true, c=false, d=true
JSON: {"exhaustive": false, "valid_input_seen": true, "counterexample_seen": false}

Report:
Inspection log
Search coverage: all 16 possible assignments
Admissible assignments observed: 1
Conclusion true among admissible observations: 1
Conclusion false among admissible observations: 0
Admissible assignment: a=true, b=false, c=true, d=false
JSON: {"exhaustive": true, "valid_input_seen": true, "counterexample_seen": false}

Report:
"""


def build_base_prompt(record: str) -> str:
    return f"{FEW_SHOT_HEADER}{record}\nJSON:"


@torch.inference_mode()
def run_base_json_extraction(model, tok, device, ga4_mod, ga4_rows, batch_size: int = 32, max_new_tokens: int = 44):
    prompts = [build_base_prompt(rep["record"]) for rep in ga4_rows]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    rows = []
    for start in range(0, len(ga4_rows), batch_size):
        chunk_reps = ga4_rows[start : start + batch_size]
        chunk_prompts = prompts[start : start + batch_size]
        enc = tok(chunk_prompts, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for rep, text in zip(chunk_reps, texts, strict=True):
            first_line = text.strip().splitlines()[0] if text.strip() else ""
            fields, err = ga4_mod.parse_json_fields(first_line)
            if fields is None:
                fields, err = ga4_mod.parse_json_fields(text)
            verdict = ga4_mod.policy(*fields) if fields is not None else None
            rows.append({
                "id": rep["id"],
                "regime": rep["regime"],
                "wording": rep["wording"],
                "gold_fields": rep["gold_fields"],
                "expected": rep["expected"],
                "extracted_fields": fields,
                "policy_verdict": verdict,
                "correct": verdict == rep["expected"],
                "parse_error": err,
            })
    return rows


def build_random_masks(n_layers: int, inter_size: int, sparsity: float, seed: int = 42) -> dict[int, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    masks = {}
    k_prune = int(round(inter_size * sparsity))
    for l in range(n_layers):
        m = torch.ones(inter_size, dtype=torch.float32)
        if k_prune > 0:
            idx = torch.argsort(torch.rand(inter_size, generator=g))[:k_prune]
            m[idx] = 0.0
        masks[l] = m
    return masks


def run_family(model_id: str, ga4_mod, a3_rows, ga4_rows, cf_pool, arc_train, arc_test, sparsities, batch_size: int):
    device = get_device()
    print(f"\n==================== {model_id} on {device} ====================", flush=True)
    model, tok = load_model_and_tokenizer(model_id, device)
    n_layers = model.config.num_hidden_layers
    inter_size = model.config.intermediate_size
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {model_id}: {n_params/1e9:.2f}B params, {n_layers} layers, inter={inter_size}", flush=True)

    # Select baseline-recalled CounterFact eval set (up to 80 recalled facts)
    cf_stats = score_fact_recall(model, tok, cf_pool, device, batch_size=batch_size, desc=f"CF base {model_id.split('/')[-1]}")
    recalled = [f for f in cf_pool if cf_stats[f.case_id].recalled]
    cf_eval = recalled[:80]
    print(f"Found {len(recalled)}/{len(cf_pool)} baseline-recalled CF facts; using {len(cf_eval)} for eval", flush=True)

    # Calibration texts: A3 (52, 2-shot + gold JSON) and ARC-Easy train (100)
    a3_cal_texts = []
    for r in a3_rows:
        g = r["gold"]
        gold_json = (
            f' {{"exhaustive": {"true" if g["exhaustive"] else "false"}, '
            f'"valid_input_seen": {"true" if g["admissible_seen"] else "false"}, '
            f'"counterexample_seen": {"true" if g["countermodel_seen"] else "false"}}}'
        )
        a3_cal_texts.append(build_base_prompt(r["record"]) + gold_json)

    letters = ["A", "B", "C", "D"]
    arc_cal_texts = []
    for ex in arc_train:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if len(labels) != 4 or ex["answerKey"] not in labels:
            continue
        ans_letter = letters[labels.index(ex["answerKey"])]
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        arc_cal_texts.append(f"Question: {ex['question']}\n{opts}\nAnswer: {ans_letter}")
        if len(arc_cal_texts) >= 100:
            break

    print("Collecting A3 and ARC-train MLP channel importance...", flush=True)
    scores_a3 = collect_mlp_channel_importance(model, tok, device, a3_cal_texts, batch_size=batch_size)
    scores_arc = collect_mlp_channel_importance(model, tok, device, arc_cal_texts, batch_size=batch_size)

    def eval_arm(label: str, masks: dict[int, torch.Tensor] | None):
        handles = register_channel_masks(model, masks) if masks is not None else []
        try:
            cf_s = score_fact_recall(model, tok, cf_eval, device, batch_size=batch_size, desc=f"CF {label}")
            cf_acc = sum(s.recalled for s in cf_s.values()) / max(1, len(cf_eval))
            arc_acc = eval_arc_easy(model, tok, device, arc_test[:100], batch_size=batch_size)
            ga4_res = run_base_json_extraction(model, tok, device, ga4_mod, ga4_rows, batch_size=32)
            gp = sum(r["correct"] for r in ga4_res) / len(ga4_res)
            gs = sum(r["extracted_fields"] is not None and r["extracted_fields"][0] == r["gold_fields"][0] for r in ga4_res) / len(ga4_res)
            gk = sum(r["parse_error"] is None for r in ga4_res) / len(ga4_res)
        finally:
            for h in handles:
                h.remove()
        rec = {
            "cf_trivia": round(cf_acc, 4),
            "ga4_policy": round(gp, 4),
            "ga4_scope": round(gs, 4),
            "ga4_parse_ok": round(gk, 4),
            "arc_easy_test": round(arc_acc, 4),
        }
        print(
            f"  {label:28s} | CF={cf_acc*100:5.1f}% | GA4={gp*100:5.1f}% (scope={gs*100:5.1f}%, parse={gk*100:5.1f}%) | ARC={arc_acc*100:5.1f}%",
            flush=True,
        )
        return rec

    base = eval_arm("baseline (0%)", None)
    runs = []
    for method in ("random", "a3_only", "multiskill_50_50"):
        for sp in sparsities:
            if method == "random":
                masks = build_random_masks(n_layers, inter_size, sp)
            elif method == "a3_only":
                masks, _ = build_multiskill_masks(scores_a3, scores_arc, sp, w_arc=0.0)
            else:
                masks, _ = build_multiskill_masks(scores_a3, scores_arc, sp, w_arc=0.5)
            rec = eval_arm(f"{method} ({int(sp*100)}%)", masks)
            runs.append({"method": method, "sparsity": sp, **rec})

    del model, tok
    _free()
    return {"model": model_id, "params": n_params, "n_cf_eval": len(cf_eval), "baseline": base, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["unsloth/Llama-3.2-3B", "unsloth/gemma-2-2b"])
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.20, 0.35, 0.50])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("results/pruning_crossfamily.json"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    ga4_mod = load_ga4_module()
    a3_rows = load_a3_reports()
    ga4_rows = ga4_mod.build_reports()
    cf_pool = load_counterfact(max_examples=1200)
    arc_train = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split="train").select(range(120)))
    arc_test = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(120)))

    if args.check_only:
        print(f"Verified cross-family pruning: models={args.models}, sparsities={args.sparsities}, {len(ga4_rows)} GA4")
        return

    all_res = {}
    for m in args.models:
        all_res[m] = run_family(m, ga4_mod, a3_rows, ga4_rows, cf_pool, arc_train, arc_test, args.sparsities, args.batch_size)
        write_results(args.output, {"config": {"models": args.models, "sparsities": args.sparsities}, "results": all_res})
    print("Saved cross-family pruning results to", args.output, flush=True)


if __name__ == "__main__":
    main()
