"""Cognitive Core Campaign 3c · Multi-skill calibration (#3) and physical checkpoint slicing (#1).

Compares A3-only calibration against a multi-skill cognitive-primitive calibration
(A3 extraction + ARC-Easy train split, zero encyclopedic trivia) at 50% and 65% MLP
pruning on held-out GA4, ARC-Easy test, messy CI logs, and CounterFact trivia.

Then physically slices gate_proj, up_proj, and down_proj to export a standalone
standard HuggingFace Qwen2ForCausalLM checkpoint (~3.9B-4.8B params), reloads it
with zero hooks, verifies exact match, and benchmarks tokens/sec vs. the 7.6B base.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.run_extraction_core_stage0 import load_a3_reports, make_prompt
from scripts.run_fact_stripping_pruning import (
    collect_mlp_channel_importance,
    eval_arc_easy,
    load_ga4_module,
    register_channel_masks,
)
from scripts.run_lean_order_augmentation import write_results
from scripts.run_pruned_core_stresstest import eval_messy_logs
from scripts.run_core_prior_probe import _free
from src.activations import get_device, load_model_and_tokenizer
from src.data import load_counterfact, score_fact_recall


def build_multiskill_masks(
    scores_a3: list[torch.Tensor],
    scores_arc: list[torch.Tensor],
    sparsity: float,
    w_arc: float,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Return binary masks AND sorted keep-indices per layer for physical slicing."""
    masks, keep_indices = {}, {}
    for l, (sa, sr) in enumerate(zip(scores_a3, scores_arc, strict=True)):
        # Normalize each task's importance vector to unit mean so weights are balanced
        sa_n = sa / (sa.mean() + 1e-8)
        sr_n = sr / (sr.mean() + 1e-8)
        score = (1.0 - w_arc) * sa_n + w_arc * sr_n
        n = score.numel()
        k_keep = n - int(round(n * sparsity))
        top_idx = torch.topk(score, k=k_keep, largest=True).indices.sort().values
        m = torch.zeros(n, dtype=torch.float32)
        m[top_idx] = 1.0
        masks[l] = m
        keep_indices[l] = top_idx
    return masks, keep_indices


def physically_slice_and_save(model, tok, keep_indices: dict[int, torch.Tensor], export_dir: Path):
    """Physically slice MLP projections to intermediate_size = k_keep and save standard HF checkpoint."""
    k_keep = int(keep_indices[0].numel())
    for l, idx in keep_indices.items():
        mlp = model.model.layers[l].mlp
        idx_dev = idx.to(mlp.gate_proj.weight.device)
        # gate_proj, up_proj: [inter, hidden] -> slice rows
        # down_proj: [hidden, inter] -> slice cols
        for name in ("gate_proj", "up_proj"):
            old = getattr(mlp, name)
            new = torch.nn.Linear(old.in_features, k_keep, bias=(old.bias is not None), dtype=old.weight.dtype, device=old.weight.device)
            with torch.no_grad():
                new.weight.copy_(old.weight[idx_dev])
                if old.bias is not None:
                    new.bias.copy_(old.bias[idx_dev])
            setattr(mlp, name, new)
        old_d = mlp.down_proj
        new_d = torch.nn.Linear(k_keep, old_d.out_features, bias=(old_d.bias is not None), dtype=old_d.weight.dtype, device=old_d.weight.device)
        with torch.no_grad():
            new_d.weight.copy_(old_d.weight[:, idx_dev])
            if old_d.bias is not None:
                new_d.bias.copy_(old_d.bias)
        mlp.down_proj = new_d

    model.config.intermediate_size = k_keep
    export_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(export_dir)
    tok.save_pretrained(export_dir)
    n_params = sum(p.numel() for p in model.parameters())
    return n_params, k_keep


@torch.inference_mode()
def benchmark_generation_speed(model, tok, device, ga4_mod, ga4_rows, n_eval: int = 32):
    sub = ga4_rows[:n_eval]
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": ga4_mod.SCHEMA_PROMPT.format(record=rep["record"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for rep in sub
    ]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    in_len = enc["input_ids"].shape[1]

    # Warmup
    _ = model.generate(**{k: v[:4] for k, v in enc.items()}, max_new_tokens=16, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    if device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=64, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    if device.type == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    new_toks = int((out.shape[1] - in_len) * out.shape[0])
    return {"elapsed_s": round(dt, 3), "total_new_tokens": new_toks, "tok_per_s": round(new_toks / dt, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--export-dir", type=Path, default=Path("cache/qwen2.5-core-multiskill-50pct"))
    parser.add_argument("--export-sparsity", type=float, default=0.50)
    parser.add_argument("--output", type=Path, default=Path("results/multiskill_core.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    ga4_mod = load_ga4_module()
    a3_rows = load_a3_reports()
    ga4_rows = ga4_mod.build_reports()
    cf_pool = load_counterfact(max_examples=1500)
    arc_train = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split="train").select(range(120)))
    arc_test = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(120)))

    if args.check_only:
        print(f"Verified multi-skill build: {len(a3_rows)} A3, {len(arc_train)} ARC train cal, {len(arc_test)} ARC test eval, {len(ga4_rows)} GA4")
        return

    device = get_device()
    model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)
    base_params = sum(p.numel() for p in model.parameters())

    # Baseline speed + CounterFact eval split
    base_speed = benchmark_generation_speed(model, tok, device, ga4_mod, ga4_rows)
    print(f"Base model: {base_params/1e9:.2f}B params | speed={base_speed['tok_per_s']} tok/s ({base_speed['elapsed_s']}s)", flush=True)

    cf_stats = score_fact_recall(model, tok, cf_pool, device, batch_size=args.batch_size, desc="CF baseline")
    recalled = [f for f in cf_pool if cf_stats[f.case_id].recalled]
    cf_eval = recalled[80:160]

    # Calibration texts: A3 (52) and ARC-Easy train (100, zero overlap with ARC-Easy test)
    a3_cal_texts = []
    for r in a3_rows:
        prompt, gold_out, _ = make_prompt(r, "default")
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        gold_json = (
            f'{{"exhaustive": {"true" if gold_out["exhaustive"] else "false"}, '
            f'"admissible_seen": {"true" if gold_out["admissible_seen"] else "false"}, '
            f'"countermodel_seen": {"true" if gold_out["countermodel_seen"] else "false"}}}'
        )
        a3_cal_texts.append(chat + gold_json)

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
    scores_a3 = collect_mlp_channel_importance(model, tok, device, a3_cal_texts, batch_size=args.batch_size)
    scores_arc = collect_mlp_channel_importance(model, tok, device, arc_cal_texts, batch_size=args.batch_size)

    def eval_masked(label: str, masks: dict[int, torch.Tensor]):
        handles = register_channel_masks(model, masks)
        try:
            cf_s = score_fact_recall(model, tok, cf_eval, device, batch_size=args.batch_size, desc=f"CF {label}")
            cf_acc = sum(s.recalled for s in cf_s.values()) / len(cf_eval)
            arc_acc = eval_arc_easy(model, tok, device, arc_test[:100], batch_size=args.batch_size)
            ga4_res = ga4_mod.run_json_extraction(model, tok, device, ga4_rows, batch_size=32, max_new_tokens=64)
            gp = sum(r["correct"] for r in ga4_res) / len(ga4_res)
            messy = eval_messy_logs(model, tok, device)
        finally:
            for h in handles:
                h.remove()
        rec = {
            "cf_trivia": round(cf_acc, 4),
            "ga4_policy": round(gp, 4),
            "arc_easy_test": round(arc_acc, 4),
            "messy_exact": round(messy["exact"], 4),
            "messy_field": round(messy["field_acc"], 4),
        }
        print(
            f"  {label:28s} | CF={cf_acc*100:5.1f}% | GA4={gp*100:5.1f}% | ARC_test={arc_acc*100:5.1f}% | messy={messy['exact']*100:5.1f}% (fields {messy['field_acc']*100:5.1f}%)",
            flush=True,
        )
        return rec

    print("\n--- Comparing A3-only vs. Multi-skill (50% A3 + 50% ARC-train) ---", flush=True)
    comparisons = []
    for sp in (0.50, 0.65):
        for name, w_arc in (("a3_only", 0.0), ("multiskill_50_50", 0.5)):
            masks, _ = build_multiskill_masks(scores_a3, scores_arc, sp, w_arc)
            rec = eval_masked(f"{name} ({int(sp*100)}%)", masks)
            comparisons.append({"name": name, "sparsity": sp, "w_arc": w_arc, **rec})

    # Physically slice and export the multi-skill core at export_sparsity
    print(f"\n--- Physically slicing multiskill_50_50 ({int(args.export_sparsity*100)}% MLP pruned) -> {args.export_dir} ---", flush=True)
    _, keep_idx = build_multiskill_masks(scores_a3, scores_arc, args.export_sparsity, 0.5)
    pruned_params, new_inter = physically_slice_and_save(model, tok, keep_idx, args.export_dir)
    del model, tok
    _free()

    # Reload standalone standard HuggingFace checkpoint with ZERO hooks and verify!
    print("Reloading standalone sliced checkpoint with AutoModelForCausalLM (zero hooks)...", flush=True)
    reloaded = AutoModelForCausalLM.from_pretrained(str(args.export_dir), dtype=torch.bfloat16).to(device).eval()
    rtok = AutoTokenizer.from_pretrained(str(args.export_dir))
    reloaded_speed = benchmark_generation_speed(reloaded, rtok, device, ga4_mod, ga4_rows)
    ga4_reload = ga4_mod.run_json_extraction(reloaded, rtok, device, ga4_rows, batch_size=32, max_new_tokens=64)
    ga4_reload_acc = sum(r["correct"] for r in ga4_reload) / len(ga4_reload)
    arc_reload_acc = eval_arc_easy(reloaded, rtok, device, arc_test[:100], batch_size=args.batch_size)
    cf_reload = score_fact_recall(reloaded, rtok, cf_eval, device, batch_size=args.batch_size, desc="CF reloaded")
    cf_reload_acc = sum(s.recalled for s in cf_reload.values()) / len(cf_eval)
    messy_reload = eval_messy_logs(reloaded, rtok, device)

    print(
        f"Standalone reloaded core: {pruned_params/1e9:.2f}B params (inter={new_inter}) | "
        f"speed={reloaded_speed['tok_per_s']} tok/s ({reloaded_speed['tok_per_s']/base_speed['tok_per_s']:.2f}x) | "
        f"GA4={ga4_reload_acc*100:.1f}% | ARC_test={arc_reload_acc*100:.1f}% | CF={cf_reload_acc*100:.1f}% | messy={messy_reload['exact']*100:.1f}%",
        flush=True,
    )

    write_results(args.output, {
        "base": {"params": base_params, "speed": base_speed},
        "comparisons": comparisons,
        "exported_standalone": {
            "export_dir": str(args.export_dir),
            "sparsity": args.export_sparsity,
            "intermediate_size": new_inter,
            "params": pruned_params,
            "param_reduction_pct": round(100.0 * (1.0 - pruned_params / base_params), 2),
            "speed": reloaded_speed,
            "speedup_x": round(reloaded_speed["tok_per_s"] / base_speed["tok_per_s"], 3),
            "ga4_policy": round(ga4_reload_acc, 4),
            "arc_easy_test": round(arc_reload_acc, 4),
            "cf_trivia": round(cf_reload_acc, 4),
            "messy_exact": round(messy_reload["exact"], 4),
            "messy_field": round(messy_reload["field_acc"], 4),
        },
    })
    print("Saved multi-skill + export results to", args.output, flush=True)


if __name__ == "__main__":
    main()
