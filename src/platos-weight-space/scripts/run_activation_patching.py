"""Stage 1 · Layer x Component Activation Patching for A3 partial-vs-exhaustive evidence.

Localizes WHERE in the transformer (attention output, MLP output, or full residual stream
across all layers) a patch from `single_confirming` into `exhaustive_preserved` shifts the
(undetermined - preserved) logit margin, and measures SELECTIVITY by applying the same mean
difference patch vector to `countermodel` and `exhaustive_empty`.

Runs offline on MPS across Qwen/Qwen2.5-7B, unsloth/Llama-3.2-3B, and unsloth/gemma-2-2b.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from scripts.run_core_prior_probe import (
    LABELS,
    _free,
    build_a3_prompts,
    eval_regimes,
    label_token_ids,
)
from src.activations import get_device, load_model_and_tokenizer


def _get_layers(model):
    return model.model.layers


@torch.no_grad()
def extract_component_acts(
    model,
    tokenizer,
    prompts: list[str],
    device: torch.device,
    desc: str = "Extract",
) -> dict[str, list[torch.Tensor]]:
    """Extract last-token outputs of resid, self_attn, and mlp for EVERY layer."""
    n_layers = len(_get_layers(model))
    store: dict[str, list[list[torch.Tensor]]] = {
        "resid": [[] for _ in range(n_layers)],
        "attn": [[] for _ in range(n_layers)],
        "mlp": [[] for _ in range(n_layers)],
    }
    handles = []

    def make_hook(comp: str, li: int):
        def h(_m, _i, out):
            x = out[0] if isinstance(out, tuple) else out
            store[comp][li].append(x[0, -1, :].detach().float().cpu())
        return h

    for li, layer in enumerate(_get_layers(model)):
        handles.append(layer.register_forward_hook(make_hook("resid", li)))
        handles.append(layer.self_attn.register_forward_hook(make_hook("attn", li)))
        handles.append(layer.mlp.register_forward_hook(make_hook("mlp", li)))

    try:
        for p in tqdm(prompts, desc=desc, leave=False):
            enc = tokenizer(p, return_tensors="pt", add_special_tokens=True).to(device)
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {
        comp: [torch.stack(store[comp][li], dim=0) for li in range(n_layers)]
        for comp in ("resid", "attn", "mlp")
    }


@torch.no_grad()
def measure_patch_effect(
    model,
    tokenizer,
    prompts_by_regime: dict[str, list[str]],
    lab_ids: dict[str, int],
    device: torch.device,
    comp: str,
    layer_idx: int,
    delta_vec: torch.Tensor,
) -> dict[str, float]:
    """Add `delta_vec` to (comp, layer_idx) at the last token and measure u-p shift per regime."""
    layer = _get_layers(model)[layer_idx]
    target_mod = layer if comp == "resid" else (layer.self_attn if comp == "attn" else layer.mlp)
    v_dev = delta_vec.to(device)

    def hook(_m, _i, out):
        if isinstance(out, tuple):
            x = out[0].clone()
            x[:, -1, :] = x[:, -1, :] + v_dev.to(x.dtype)
            return (x,) + out[1:]
        x = out.clone()
        x[:, -1, :] = x[:, -1, :] + v_dev.to(x.dtype)
        return x

    handle = target_mod.register_forward_hook(hook)
    up: dict[str, float] = {}
    try:
        for regime, plist in prompts_by_regime.items():
            s = 0.0
            for p in plist:
                enc = tokenizer(p, return_tensors="pt", add_special_tokens=True).to(device)
                logits = model(**enc, use_cache=False).logits[0, -1, :].float()
                s += float((logits[lab_ids["undetermined"]] - logits[lab_ids["preserved"]]).item())
            up[regime] = s / max(len(plist), 1)
    finally:
        handle.remove()
    return up


def run_model_patching(model_name: str, prompts_def: dict[str, list[str]], device: torch.device) -> dict:
    print(f"\n=== Activation Patching: {model_name} ===", flush=True)
    model, tok = load_model_and_tokenizer(model_name, device)
    lab = label_token_ids(tok)
    n_layers = len(_get_layers(model))
    print(f"Layers: {n_layers} | label first tokens: {lab}", flush=True)

    base_summary, _ = eval_regimes(model, tok, prompts_def, lab, device)
    base_up = {r: base_summary[r]["u_minus_p"] for r in base_summary}

    s_acts = extract_component_acts(model, tok, prompts_def["single_confirming"], device, desc="single")
    e_acts = extract_component_acts(model, tok, prompts_def["exhaustive_preserved"], device, desc="exh")

    # Also test a matched-swap check: patch actual per-item (single_i - exh_i) into exh_i
    records = []
    # Sweep every layer for attn, mlp, and resid (fast: 12 prompts x 4 regimes = 48 short passes per site)
    for li in tqdm(range(n_layers), desc="Patch sweep"):
        for comp in ("attn", "mlp", "resid"):
            diff = (s_acts[comp][li] - e_acts[comp][li]).mean(dim=0)
            norm = float(diff.norm().item())
            if norm < 1e-8 or not torch.isfinite(diff).all():
                continue
            post_up = measure_patch_effect(model, tok, prompts_def, lab, device, comp, li, diff)
            du = {r: post_up[r] - base_up[r] for r in base_up}
            other_mean = (du["countermodel"] + du["exhaustive_empty"]) / 2.0
            # Contrastive selectivity: shift on (exhaustive_preserved + single_confirming) vs decisive (cm, empty)
            exh_to_u = du["exhaustive_preserved"]
            single_to_u = du["single_confirming"]
            sel_vs_decisive = 0.5 * (exh_to_u + single_to_u) - other_mean
            # Ratio of effect vs decisive shift (avoid blowup when other_mean is tiny)
            records.append({
                "layer": li,
                "comp": comp,
                "norm": norm,
                "du_single": single_to_u,
                "du_exh": exh_to_u,
                "du_cm": du["countermodel"],
                "du_empty": du["exhaustive_empty"],
                "sel_vs_decisive": sel_vs_decisive,
                "du_exh_minus_cm": exh_to_u - du["countermodel"],
            })

    # Print top-5 by |du_exh| and top-5 by sel_vs_decisive
    by_mag = sorted(records, key=lambda r: abs(r["du_exh"]), reverse=True)[:5]
    by_sel = sorted(records, key=lambda r: r["sel_vs_decisive"], reverse=True)[:5]
    print("  Top 5 by |du_exh| (total causal effect):")
    for r in by_mag:
        print(f"    L{r['layer']:2d} {r['comp']:5s} du_exh={r['du_exh']:+.3f} du_s={r['du_single']:+.3f} du_cm={r['du_cm']:+.3f} du_emp={r['du_empty']:+.3f} sel={r['sel_vs_decisive']:+.3f}")
    print("  Top 5 by selectivity (vs countermodel/empty):")
    for r in by_sel:
        print(f"    L{r['layer']:2d} {r['comp']:5s} du_exh={r['du_exh']:+.3f} du_s={r['du_single']:+.3f} du_cm={r['du_cm']:+.3f} du_emp={r['du_empty']:+.3f} sel={r['sel_vs_decisive']:+.3f}")

    del model, tok
    _free()
    return {
        "model": model_name,
        "n_layers": n_layers,
        "baseline": base_summary,
        "sites": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen2.5-7B", "unsloth/Llama-3.2-3B", "unsloth/gemma-2-2b"],
    )
    parser.add_argument("--output", type=Path, default=Path("results/activation_patching.json"))
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}", flush=True)
    prompts_def = build_a3_prompts("default")

    results = {}
    for m in args.models:
        results[m] = run_model_patching(m, prompts_def, device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.output}", flush=True)


if __name__ == "__main__":
    main()
