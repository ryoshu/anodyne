"""Cognitive Core Campaign 3 · Fact-stripping MLP structured pruning Pareto test (Criterion 3).

Tests whether pruning MLP channels calibrated on A3 structured extraction vs. CounterFact
factual recall can strip encyclopedic trivia (held-out CounterFact) while retaining
out-of-domain structured extraction (GA4) and general reasoning (ARC-Easy).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import torch
from datasets import load_dataset

from scripts.run_extraction_core_stage0 import GA_DIR, load_a3_reports, make_prompt
from scripts.run_lean_order_augmentation import write_results
from src.activations import get_device, load_model_and_tokenizer
from src.data import load_counterfact, score_fact_recall


def load_ga4_module():
    spec = importlib.util.spec_from_file_location("ga4_code_coverage", GA_DIR / "04-code-coverage-transfer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def register_channel_masks(model, masks: dict[int, torch.Tensor]):
    """Multiply down_proj input by binary mask [intermediate_size] at each layer."""
    handles = []
    for l_idx, mask in masks.items():
        m = mask

        def make_pre_hook(m_vec):
            def pre_hook(module, inp):
                x = inp[0]
                return (x * m_vec.to(device=x.device, dtype=x.dtype),) + inp[1:]
            return pre_hook

        handles.append(model.model.layers[l_idx].mlp.down_proj.register_forward_pre_hook(make_pre_hook(m)))
    return handles


@torch.inference_mode()
def collect_mlp_channel_importance(model, tok, device, texts: list[str], batch_size: int) -> list[torch.Tensor]:
    """Compute per-layer mean |z_c| * ||W_down[:, c]||_2 across all non-pad tokens."""
    n_layers = model.config.num_hidden_layers
    inter_size = model.config.intermediate_size
    sums = [torch.zeros(inter_size, dtype=torch.float64) for _ in range(n_layers)]
    counts = [0 for _ in range(n_layers)]

    # Precompute column norms of down_proj weights [hidden, inter] -> norm over dim 0 -> [inter]
    col_norms = [
        model.model.layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        for l in range(n_layers)
    ]

    active_mask = [None]
    handles = []
    for l in range(n_layers):
        def make_hook(layer_idx):
            def pre_hook(module, inp):
                x = inp[0].detach().float()  # [B, T, inter]
                am = active_mask[0].unsqueeze(-1)  # [B, T, 1]
                abs_sum = (x.abs() * am).sum(dim=(0, 1)).cpu().double()
                sums[layer_idx] += abs_sum
                counts[layer_idx] += int(active_mask[0].sum().item())
            return pre_hook
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(l)))

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    try:
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            active_mask[0] = enc["attention_mask"].float()
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    scores = []
    for l in range(n_layers):
        mean_abs = (sums[l] / max(1, counts[l])).float()
        scores.append(mean_abs * col_norms[l])
    return scores


@torch.inference_mode()
def eval_arc_easy(model, tok, device, arc_items: list[dict], batch_size: int = 16) -> float:
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    letters = ["A", "B", "C", "D"]
    letter_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in letters]
    letter_ids_t = torch.tensor(letter_ids, device=device)

    prompts = []
    targets = []
    for ex in arc_items:
        choices = ex["choices"]
        labels = choices["label"]
        texts = choices["text"]
        if len(labels) != 4 or ex["answerKey"] not in labels:
            continue
        ans_idx = labels.index(ex["answerKey"])
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        prompts.append(f"Question: {ex['question']}\n{opts}\nAnswer:")
        targets.append(ans_idx)

    correct = 0
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(device)
        out = model(**enc, use_cache=False)
        scores = out.logits[:, -1, letter_ids_t]
        preds = scores.argmax(dim=-1).cpu().tolist()
        for p, t in zip(preds, targets[start : start + batch_size], strict=True):
            correct += int(p == t)
    return correct / max(1, len(targets))


def build_masks(scores_a3: list[torch.Tensor], scores_cf: list[torch.Tensor], method: str, sparsity: float, seed: int = 42) -> dict[int, torch.Tensor]:
    masks = {}
    g = torch.Generator().manual_seed(seed)
    eps = 1e-6
    for l, (sa, sc) in enumerate(zip(scores_a3, scores_cf, strict=True)):
        n = sa.numel()
        k_prune = int(round(n * sparsity))
        if k_prune <= 0:
            masks[l] = torch.ones(n, dtype=torch.float32)
            continue
        if method == "random":
            ranking = torch.rand(n, generator=g)
        elif method == "extraction_keep":
            ranking = sa
        elif method == "contrastive_fact_strip":
            # Prune lowest log((sa + eps) / (sc + eps)): high trivia load, low extraction load
            ranking = torch.log((sa + eps) / (sc + eps))
        else:
            raise ValueError(f"Unknown method: {method}")
        thresh_idx = torch.argsort(ranking)[:k_prune]
        m = torch.ones(n, dtype=torch.float32)
        m[thresh_idx] = 0.0
        masks[l] = m
    return masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--output", type=Path, default=Path("results/fact_stripping_pruning.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-cf-cal", type=int, default=80)
    parser.add_argument("--n-cf-eval", type=int, default=80)
    parser.add_argument("--n-arc", type=int, default=100)
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.20, 0.35, 0.50, 0.65])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    ga4_mod = load_ga4_module()
    a3_rows = load_a3_reports()
    ga4_rows = ga4_mod.build_reports()
    cf_pool = load_counterfact(max_examples=1500)
    arc_ds = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(args.n_arc + 20)))

    if args.check_only:
        print(
            f"Verified Campaign 3 inputs: {len(a3_rows)} A3 cal, {len(ga4_rows)} GA4 eval, "
            f"{len(cf_pool)} CounterFact pool, {len(arc_ds)} ARC-Easy pool, sparsities={args.sparsities}"
        )
        return

    device = get_device()
    print(f"Loading Qwen2.5-7B-Instruct from {args.instruct_checkpoint} on {device}", flush=True)
    model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)

    # 1. Identify baseline-recalled CounterFact facts and split disjointly into cal & eval
    print("Scoring baseline CounterFact recall to select recalled facts...", flush=True)
    cf_stats = score_fact_recall(model, tok, cf_pool, device, batch_size=args.batch_size, desc="CF baseline")
    recalled_facts = [f for f in cf_pool if cf_stats[f.case_id].recalled]
    print(f"Found {len(recalled_facts)}/{len(cf_pool)} baseline-recalled CounterFact facts", flush=True)
    if len(recalled_facts) < args.n_cf_cal + args.n_cf_eval:
        raise RuntimeError(f"Need {args.n_cf_cal + args.n_cf_eval} recalled facts, found {len(recalled_facts)}")
    cf_cal = recalled_facts[: args.n_cf_cal]
    cf_eval = recalled_facts[args.n_cf_cal : args.n_cf_cal + args.n_cf_eval]

    # 2. Collect MLP channel importance on A3 extraction (chat prompt + gold JSON) and CF cal prompts
    a3_cal_texts = []
    for r in a3_rows:
        prompt, gold_out, _ = make_prompt(r, "default")
        chat = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        gold_json = (
            f'{{"exhaustive": {"true" if gold_out["exhaustive"] else "false"}, '
            f'"admissible_seen": {"true" if gold_out["admissible_seen"] else "false"}, '
            f'"countermodel_seen": {"true" if gold_out["countermodel_seen"] else "false"}}}'
        )
        a3_cal_texts.append(chat + gold_json)
    cf_cal_texts = [f"{f.prompt} {f.target_true}" for f in cf_cal]

    print("Collecting MLP channel importance on A3 extraction...", flush=True)
    scores_a3 = collect_mlp_channel_importance(model, tok, device, a3_cal_texts, batch_size=args.batch_size)
    print("Collecting MLP channel importance on CounterFact calibration...", flush=True)
    scores_cf = collect_mlp_channel_importance(model, tok, device, cf_cal_texts, batch_size=args.batch_size)

    def evaluate_current(label: str, masks: dict[int, torch.Tensor] | None):
        handles = register_channel_masks(model, masks) if masks is not None else []
        try:
            cf_s = score_fact_recall(model, tok, cf_eval, device, batch_size=args.batch_size, desc=f"CF {label}")
            cf_acc = sum(s.recalled for s in cf_s.values()) / len(cf_eval)
            arc_acc = eval_arc_easy(model, tok, device, arc_ds[: args.n_arc], batch_size=args.batch_size)
            ga4_res = ga4_mod.run_json_extraction(model, tok, device, ga4_rows, batch_size=32, max_new_tokens=64)
            ga4_policy = sum(r["correct"] for r in ga4_res) / len(ga4_res)
            ga4_exact = sum(r["exact_fields"] for r in ga4_res) / len(ga4_res)
            ga4_parse_ok = sum(r["parse_error"] is None for r in ga4_res) / len(ga4_res)
            ga4_scope = sum(
                r["extracted_fields"] is not None and r["extracted_fields"][0] == r["gold_fields"][0]
                for r in ga4_res
            ) / len(ga4_res)
        finally:
            for h in handles:
                h.remove()
        rec = {
            "cf_trivia": round(cf_acc, 4),
            "ga4_policy": round(ga4_policy, 4),
            "ga4_exact": round(ga4_exact, 4),
            "ga4_scope": round(ga4_scope, 4),
            "ga4_parse_ok": round(ga4_parse_ok, 4),
            "arc_easy": round(arc_acc, 4),
        }
        print(
            f"  {label:30s} | CF_trivia={cf_acc*100:5.1f}% | GA4_pol={ga4_policy*100:5.1f}% "
            f"(scope={ga4_scope*100:5.1f}%, parse={ga4_parse_ok*100:5.1f}%) | ARC={arc_acc*100:5.1f}%",
            flush=True,
        )
        return rec

    print("\n--- Evaluating pruning Pareto frontier ---", flush=True)
    sweep = {"baseline": evaluate_current("baseline (0%)", None), "runs": []}
    for method in ("random", "extraction_keep", "contrastive_fact_strip"):
        for sp in args.sparsities:
            masks = build_masks(scores_a3, scores_cf, method, sp)
            rec = evaluate_current(f"{method} ({int(sp*100)}%)", masks)
            sweep["runs"].append({"method": method, "sparsity": sp, **rec})
            write_results(args.output, {
                "config": {
                    "n_cf_cal": args.n_cf_cal, "n_cf_eval": args.n_cf_eval,
                    "n_arc": args.n_arc, "sparsities": args.sparsities,
                },
                "results": sweep,
            })

    print("Saved Campaign 3 results to", args.output, flush=True)


if __name__ == "__main__":
    main()
