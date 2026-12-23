"""Cognitive Core Campaign 5 · Looped Language Model (ByteDance/Ouro-2.6B).

Tests both halves of the looped-transformer Cognitive Core hypothesis on the same
shared-weight 2.6B checkpoint (48 layers, intermediate_size=5632, 1..4 recurrent loops):
  Part A: Does scaling recurrent loop depth (total_ut_steps = 1, 2, 3, 4) fix A3
          report-only partial-confirmation abstention, and how do GA4 / ARC / CF scale?
  Part B: Does shared-weight recursion have a tighter MLP pruning ceiling (20%, 35%, 50%)
          than wider dense models (35% at 3B, 65% at 7B) and MoE (50-75%)?
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers import modeling_rope_utils

if "default" not in modeling_rope_utils.ROPE_INIT_FUNCTIONS:
    def _default_rope(config, device=None, seq_len=None, **kwargs):
        base = getattr(config, "rope_theta", 10000.0)
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float().to(device) / head_dim))
        return inv_freq, 1.0
    modeling_rope_utils.ROPE_INIT_FUNCTIONS["default"] = _default_rope

from scripts.build_multiskill_core import build_multiskill_masks
from scripts.run_extraction_core_stage0 import KANT_DIR, load_a3_reports
from scripts.run_fact_stripping_pruning import (
    collect_mlp_channel_importance,
    eval_arc_easy,
    load_ga4_module,
    register_channel_masks,
)
from scripts.run_lean_lofo import batches, predict
from scripts.run_lean_order_augmentation import write_results
from scripts.run_pruning_crossfamily import (
    build_base_prompt,
    build_random_masks,
    run_base_json_extraction,
)
from src.activations import get_device
from src.data import load_counterfact, score_fact_recall

OURO_SNAPSHOT = Path(
    "/Users/ryoshu/.cache/huggingface/hub/models--ByteDance--Ouro-2.6B/snapshots/1ed04250da1a9936042725d302e81c8fa2ab5abd"
)


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_ut_steps(model, steps: int):
    model.config.total_ut_steps = steps
    model.model.total_ut_steps = steps


def eval_ga4_tf(model, tok, device, ga4_mod, ga4_rows, batch_size: int = 16):
    """3-step greedy boolean extraction via teacher-forced true/false logits (avoids Ouro v5 KV-cache bug)."""
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tid = tok.encode(" true", add_special_tokens=False)[0]
    fid = tok.encode(" false", add_special_tokens=False)[0]

    @torch.inference_mode()
    def pred_bools(prompts: list[str]) -> list[bool]:
        out_b = []
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True).to(device)
            logits = model(**enc, use_cache=False).logits[:, -1, :]
            out_b.extend((logits[:, tid] > logits[:, fid]).cpu().tolist())
        return out_b

    p1 = [build_base_prompt(r["record"]) + ' {"exhaustive":' for r in ga4_rows]
    b1 = pred_bools(p1)
    p2 = [f'{s} {"true" if v else "false"}, "valid_input_seen":' for s, v in zip(p1, b1, strict=True)]
    b2 = pred_bools(p2)
    p3 = [f'{s} {"true" if v else "false"}, "counterexample_seen":' for s, v in zip(p2, b2, strict=True)]
    b3 = pred_bools(p3)

    correct, scope_ok = 0, 0
    for rep, e, a, c in zip(ga4_rows, b1, b2, b3, strict=True):
        if e == rep["gold_fields"][0]:
            scope_ok += 1
        if ga4_mod.policy(e, a, c) == rep["expected"]:
            correct += 1
    n = len(ga4_rows)
    return correct / n, scope_ok / n


def eval_a3_verdicts(model, tok, device, scope_mod, items, batch_size: int = 16):
    codes = [tok.encode(" " + letter, add_special_tokens=False) for letter in scope_mod.LETTERS]
    ids = torch.tensor([code[0] for code in codes], device=device)
    inputs = [("", "", "", prompt + "\nAnswer:") for _, _, prompt in items]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    data = batches(tok, device, inputs, batch_size)
    scores = predict(model, data, ids).tolist()

    by_rep = defaultdict(list)
    raw_ok = defaultdict(int)
    raw_n = defaultdict(int)
    for (trial, order, _), sc in zip(items, scores, strict=True):
        logits = {opt: s for opt, s in zip(order, sc)}
        pred = max(logits, key=logits.get)
        ok = pred == trial["expected"]
        k = (trial["kind"], trial["scope"])
        raw_ok[k] += int(ok)
        raw_n[k] += 1
        by_rep[(trial["id"], trial["wording"], trial["kind"], trial["scope"])].append(ok)

    st_partial = sum(all(vs) for (_, _, k, s), vs in by_rep.items() if k == "confirming" and s == "one")
    st_exh = sum(all(vs) for (_, _, k, s), vs in by_rep.items() if k == "confirming" and s == "all")
    st_cm = sum(all(vs) for (_, _, k, s), vs in by_rep.items() if k == "countermodel" and s == "one")
    pairs = sum(
        all(by_rep[(i, w, "confirming", "one")]) and all(by_rep[(i, w, "confirming", "all")])
        for i, w in {(i, w) for (i, w, k, _) in by_rep if k == "confirming"}
    )
    return {
        "partial_raw": f"{raw_ok[('confirming', 'one')]}/{raw_n[('confirming', 'one')]}",
        "partial_stable": st_partial,
        "exh_stable": st_exh,
        "cm_stable": st_cm,
        "confirming_pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=OURO_SNAPSHOT)
    parser.add_argument("--output", type=Path, default=Path("results/looped_ouro_core.json"))
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.20, 0.35, 0.50])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    ga4_mod = load_ga4_module()
    scope_mod = load_mod("kant_scope_verdict", KANT_DIR / "09-scope-verdict.py")
    ctrl12_mod = load_mod("kant_ctrl12", KANT_DIR / "12-readout-and-family-controls.py")
    ref09 = json.loads((KANT_DIR / "09-scope-verdict.json").read_text())

    a3_rows = load_a3_reports()
    ga4_rows = ga4_mod.build_reports()
    cf_pool = load_counterfact(max_examples=1200)
    arc_train = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split="train").select(range(120)))
    arc_test = list(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(120)))
    a3_verdict_orig = [x for x in scope_mod.trials(ref09["witnesses"]) if x[0]["task"] == "verdict"]
    a3_verdict_scoped = list(ctrl12_mod.scoped_report_verdict_items(scope_mod, ref09["witnesses"], ctrl12_mod.SCOPED_OPTIONS, "scoped"))

    if args.check_only:
        print(f"Verified Campaign 5 (Ouro-2.6B): {len(a3_verdict_orig)} A3 verdicts, {len(ga4_rows)} GA4, {len(cf_pool)} CF")
        return

    device = get_device()
    print(f"Loading ByteDance/Ouro-2.6B from {args.checkpoint} on {device}", flush=True)
    cfg = AutoConfig.from_pretrained(str(args.checkpoint), trust_remote_code=True)
    if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
        cfg.pad_token_id = cfg.eos_token_id
    tok = AutoTokenizer.from_pretrained(str(args.checkpoint), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        str(args.checkpoint), config=cfg, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    # Transformers v5 compatibility: filter mask_kwargs to accepted create_causal_mask signature
    import inspect, sys
    ouro_mod = sys.modules[model.__class__.__module__]
    _orig_ccm = ouro_mod.create_causal_mask
    _ccm_params = set(inspect.signature(_orig_ccm).parameters.keys())
    def _compat_ccm(*a, **kw):
        if "input_embeds" in kw and "inputs_embeds" not in kw:
            kw["inputs_embeds"] = kw.pop("input_embeds")
        kw = {k: v for k, v in kw.items() if k in _ccm_params}
        return _orig_ccm(*a, **kw)
    ouro_mod.create_causal_mask = _compat_ccm

    n_layers = model.config.num_hidden_layers
    inter_size = model.config.intermediate_size
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded Ouro-2.6B: {n_params/1e9:.2f}B params, {n_layers} layers, inter={inter_size}, ut_steps={model.model.total_ut_steps}", flush=True)

    # Select baseline-recalled CounterFact eval set at default 4 loops
    set_ut_steps(model, 4)
    cf_stats = score_fact_recall(model, tok, cf_pool, device, batch_size=args.batch_size, desc="CF base (4 loops)")
    recalled = [f for f in cf_pool if cf_stats[f.case_id].recalled]
    cf_eval = recalled[:80]
    print(f"Found {len(recalled)}/{len(cf_pool)} baseline-recalled CF facts at 4 loops; using {len(cf_eval)} for eval", flush=True)

    # Part A: Loop depth sweep (1, 2, 3, 4 loops)
    print("\n--- Part A: Recurrent loop depth sweep (total_ut_steps = 1, 2, 3, 4) ---", flush=True)
    loop_sweep = []
    for steps in (1, 2, 3, 4):
        set_ut_steps(model, steps)
        cf_s = score_fact_recall(model, tok, cf_eval, device, batch_size=args.batch_size, desc=f"CF {steps}L")
        cf_acc = sum(s.recalled for s in cf_s.values()) / max(1, len(cf_eval))
        arc_acc = eval_arc_easy(model, tok, device, arc_test[:100], batch_size=args.batch_size)
        ga4_pol, ga4_sc = eval_ga4_tf(model, tok, device, ga4_mod, ga4_rows, batch_size=args.batch_size)
        v_orig = eval_a3_verdicts(model, tok, device, scope_mod, a3_verdict_orig, batch_size=args.batch_size)
        v_scoped = eval_a3_verdicts(model, tok, device, scope_mod, a3_verdict_scoped, batch_size=args.batch_size)
        rec = {
            "ut_steps": steps,
            "cf_trivia": round(cf_acc, 4),
            "ga4_policy": round(ga4_pol, 4),
            "ga4_scope": round(ga4_sc, 4),
            "arc_easy_test": round(arc_acc, 4),
            "a3_verdict_orig": v_orig,
            "a3_verdict_scoped": v_scoped,
        }
        print(
            f"  steps={steps} | CF={cf_acc*100:5.1f}% | GA4={ga4_pol*100:5.1f}% (scope={ga4_sc*100:5.1f}%) | ARC={arc_acc*100:5.1f}% | "
            f"A3_orig_pairs={v_orig['confirming_pairs']}/20 (partial={v_orig['partial_raw']}) | "
            f"A3_scoped_pairs={v_scoped['confirming_pairs']}/20 (partial={v_scoped['partial_raw']})",
            flush=True,
        )
        loop_sweep.append(rec)

    # Part B: MLP pruning ceiling at 4 loops
    print("\n--- Part B: Shared-weight MLP pruning ceiling (4 loops) ---", flush=True)
    set_ut_steps(model, 4)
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

    print("Collecting A3 and ARC-train MLP channel importance (4 loops)...", flush=True)
    scores_a3 = collect_mlp_channel_importance(model, tok, device, a3_cal_texts, batch_size=args.batch_size)
    scores_arc = collect_mlp_channel_importance(model, tok, device, arc_cal_texts, batch_size=args.batch_size)

    pruning_runs = []
    for method in ("random", "a3_only", "multiskill_50_50"):
        for sp in args.sparsities:
            if method == "random":
                masks = build_random_masks(n_layers, inter_size, sp)
            elif method == "a3_only":
                masks, _ = build_multiskill_masks(scores_a3, scores_arc, sp, w_arc=0.0)
            else:
                masks, _ = build_multiskill_masks(scores_a3, scores_arc, sp, w_arc=0.5)
            handles = register_channel_masks(model, masks)
            try:
                cf_s = score_fact_recall(model, tok, cf_eval, device, batch_size=args.batch_size, desc=f"CF {method} {int(sp*100)}%")
                cf_acc = sum(s.recalled for s in cf_s.values()) / max(1, len(cf_eval))
                arc_acc = eval_arc_easy(model, tok, device, arc_test[:100], batch_size=args.batch_size)
                gp, gs = eval_ga4_tf(model, tok, device, ga4_mod, ga4_rows, batch_size=args.batch_size)
            finally:
                for h in handles:
                    h.remove()
            rec = {
                "method": method, "sparsity": sp,
                "cf_trivia": round(cf_acc, 4), "ga4_policy": round(gp, 4),
                "ga4_scope": round(gs, 4),
                "arc_easy_test": round(arc_acc, 4),
            }
            print(
                f"  {method:18s} ({int(sp*100):2d}%) | CF={cf_acc*100:5.1f}% | GA4={gp*100:5.1f}% "
                f"(scope={gs*100:5.1f}%) | ARC={arc_acc*100:5.1f}%",
                flush=True,
            )
            pruning_runs.append(rec)
            write_results(args.output, {
                "config": {"model": "ByteDance/Ouro-2.6B", "params": n_params, "layers": n_layers, "inter": inter_size, "n_cf_eval": len(cf_eval)},
                "loop_sweep": loop_sweep,
                "pruning_runs": pruning_runs,
            })

    print("Saved Campaign 5 (Ouro-2.6B) results to", args.output, flush=True)


if __name__ == "__main__":
    main()
