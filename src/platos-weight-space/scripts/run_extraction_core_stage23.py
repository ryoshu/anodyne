"""Cognitive Core Protocol 2 · Stages 2-4: 2x2 semantic vs. boolean-output decomposition,
matched-rank ablation (Criterion 2), and polarity-consistent cross-domain grafting (Criteria 3-4).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_extraction_core_stage0 import load_a3_reports, load_ga4_reports
from scripts.run_extraction_core_stage1 import build_decision_prefix, collect_layer_residuals
from scripts.run_lean_order_augmentation import write_results
from src.activations import get_device, load_model_and_tokenizer


def orthonormal_basis(vecs: torch.Tensor, k: int) -> torch.Tensor:
    """Return top-k orthonormal right singular vectors [d, k] of vecs [N, d]."""
    _, _, Vh = torch.linalg.svd(vecs.float(), full_matrices=False)
    return Vh[:k].T.contiguous()


def project_out(vecs: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Project out columns of orthonormal basis [d, r] from rows of vecs [N, d]."""
    return vecs - (vecs @ basis) @ basis.T


@torch.inference_mode()
def score_teacher_forced_with_hooks(model, tok, device, rows, condition: str, tid: int, fid: int, hooks_by_layer: dict, batch_size: int):
    prefixes = [build_decision_prefix(tok, r, condition) for r in rows]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    handles = []
    layers_mod = model.model.layers
    for l_idx, fn in hooks_by_layer.items():
        handles.append(layers_mod[l_idx].register_forward_hook(fn))

    margins = []
    try:
        for start in range(0, len(prefixes), batch_size):
            chunk = prefixes[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            out = model(**enc, use_cache=False)
            last = out.logits[:, -1, :].float()
            margins.append((last[:, tid] - last[:, fid]).cpu())
    finally:
        for h in handles:
            h.remove()

    m = torch.cat(margins, dim=0)
    exh = torch.tensor([r["gold"]["exhaustive"] for r in rows])
    target_true = (~exh) if condition == "inverted" else exh
    acc = float(((m > 0) == target_true).float().mean().item())
    return acc, m


def make_ablation_hook(basis: torch.Tensor):
    """Zero out the subspace spanned by orthonormal basis [d, k] at the last token."""
    P = basis  # [d, k]

    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        p = P.to(device=h.device, dtype=h.dtype)
        # Ablate at all positions or decision position — ablate across all tokens to test full causal necessity
        proj = (h @ p) @ p.T
        h_new = h - proj
        if isinstance(out, tuple):
            return (h_new,) + out[1:]
        return h_new

    return hook


def make_graft_hook(basis: torch.Tensor, donor_mean_proj: torch.Tensor):
    """Replace the projection onto basis [d, k] at the final token with donor_mean_proj [k]."""
    P = basis
    c_donor = donor_mean_proj

    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        p = P.to(device=h.device, dtype=h.dtype)
        c = c_donor.to(device=h.device, dtype=h.dtype)
        h_new = h.clone()
        last = h_new[:, -1, :]
        cur_proj = (last @ p) @ p.T
        new_proj = c @ p.T
        h_new[:, -1, :] = last - cur_proj + new_proj
        if isinstance(out, tuple):
            return (h_new,) + out[1:]
        return h_new

    return hook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--output", type=Path, default=Path("results/extraction_core_stage23.json"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    a3 = load_a3_reports()
    ga4 = load_ga4_reports()
    all_rows = a3 + ga4
    if args.check_only:
        print(f"Verified Stages 2-4: {len(a3)} A3 (fit) -> {len(ga4)} GA4 (held-out eval), rank={args.rank}")
        return

    device = get_device()
    print(f"Loading Qwen2.5-7B-Instruct from {args.instruct_checkpoint} on {device}", flush=True)
    model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)

    # 1. Collect 2x2 residuals (default + inverted) across all layers
    H_def, _, tid, fid = collect_layer_residuals(model, tok, device, all_rows, "default", args.batch_size)
    H_inv, _, _, _ = collect_layer_residuals(model, tok, device, all_rows, "inverted", args.batch_size)

    exh_mask = torch.tensor([r["gold"]["exhaustive"] for r in all_rows])
    a3_mask = torch.tensor([r["domain"] == "A3" for r in all_rows])
    ga4_mask = ~a3_mask

    # 2x2 factorial decomposition at each layer:
    #   semantic_vec = 0.5 * ((def[exh] - def[~exh]) + (inv[exh] - inv[~exh]))
    #   bool_out_vec = 0.5 * ((def[exh] - def[~exh]) + (inv[~exh] - inv[exh]))
    decomp = []
    for l in range(len(H_def)):
        hd, hi = H_def[l], H_inv[l]
        sem_a3 = 0.5 * ((hd[a3_mask & exh_mask].mean(0) - hd[a3_mask & ~exh_mask].mean(0))
                        + (hi[a3_mask & exh_mask].mean(0) - hi[a3_mask & ~exh_mask].mean(0)))
        sem_ga4 = 0.5 * ((hd[ga4_mask & exh_mask].mean(0) - hd[ga4_mask & ~exh_mask].mean(0))
                         + (hi[ga4_mask & exh_mask].mean(0) - hi[ga4_mask & ~exh_mask].mean(0)))
        out_a3 = 0.5 * ((hd[a3_mask & exh_mask].mean(0) - hd[a3_mask & ~exh_mask].mean(0))
                        + (hi[a3_mask & ~exh_mask].mean(0) - hi[a3_mask & exh_mask].mean(0)))
        out_ga4 = 0.5 * ((hd[ga4_mask & exh_mask].mean(0) - hd[ga4_mask & ~exh_mask].mean(0))
                         + (hi[ga4_mask & ~exh_mask].mean(0) - hi[ga4_mask & exh_mask].mean(0)))
        cos_sem = float((F.normalize(sem_a3, dim=0) @ F.normalize(sem_ga4, dim=0)).item())
        cos_out = float((F.normalize(out_a3, dim=0) @ F.normalize(out_ga4, dim=0)).item())
        sem_norm = float(sem_a3.norm().item())
        out_norm = float(out_a3.norm().item())
        decomp.append({
            "layer": l,
            "cos_semantic_domain": round(cos_sem, 4),
            "cos_bool_out_domain": round(cos_out, 4),
            "sem_norm_a3": round(sem_norm, 3),
            "out_norm_a3": round(out_norm, 3),
        })

    print("\n2x2 Decomposition (cross-domain A3<->GA4 cosine):")
    for r in decomp:
        if r["layer"] in (0, 1, 2, 10, 14, 16, 18, 19, 20, 21, 22, 23, 24, 25, 27):
            print(f"  L{r['layer']:02d}: cos_sem={r['cos_semantic_domain']:+.3f} (norm {r['sem_norm_a3']:.2f}) | cos_out={r['cos_bool_out_domain']:+.3f} (norm {r['out_norm_a3']:.2f})")

    # Pick top-3 mid/late semantic layers (excluding L00 embedding) by cos_semantic_domain
    candidates = [r for r in decomp if 4 <= r["layer"] <= 24]
    top_sem = sorted(candidates, key=lambda r: r["cos_semantic_domain"], reverse=True)[:3]
    sem_layers = sorted(r["layer"] for r in top_sem)
    # Nearby control layers: shift by -4 (clamped >= 4) and distinct from sem_layers
    ctrl_layers = []
    for l in sem_layers:
        cand = max(4, l - 4)
        while cand in sem_layers or cand in ctrl_layers:
            cand = max(1, cand - 1)
        ctrl_layers.append(cand)
    ctrl_layers = sorted(ctrl_layers)
    late_layers = [23, 24, 25]
    print(f"\nSelected semantic layers: {sem_layers} | Nearby control: {ctrl_layers} | Late output layers: {late_layers}", flush=True)

    # Fit rank-k subspaces on A3 ONLY
    def fit_subspaces(layer_list):
        sem_bases, out_bases = {}, {}
        for l in layer_list:
            hd, hi = H_def[l][a3_mask], H_inv[l][a3_mask]
            e = exh_mask[a3_mask]
            # Semantic vectors: average def and inv per report, then center by class
            h_sem = 0.5 * (hd + hi)
            # Pairwise/centered differences: subtract overall mean and keep contrast
            v_sem_mean = (h_sem[e].mean(0) - h_sem[~e].mean(0)).unsqueeze(0)
            # Boolean output direction on A3
            v_out_mean = (0.5 * ((hd[e].mean(0) - hd[~e].mean(0)) + (hi[~e].mean(0) - hi[e].mean(0)))).unsqueeze(0)
            out_b = orthonormal_basis(torch.cat([v_out_mean, hd[e] - hi[e], hi[~e] - hd[~e]], dim=0), args.rank)
            # Orthogonalize semantic subspace against boolean-output basis!
            sem_mat = torch.cat([v_sem_mean, h_sem[e] - h_sem[~e].mean(0, keepdim=True), h_sem[~e] - h_sem[e].mean(0, keepdim=True)], dim=0)
            sem_mat_orth = project_out(sem_mat, out_b)
            sem_b = orthonormal_basis(sem_mat_orth, args.rank)
            sem_bases[l] = sem_b
            out_bases[l] = out_b
        return sem_bases, out_bases

    sem_bases_core, _ = fit_subspaces(sem_layers)
    sem_bases_ctrl, _ = fit_subspaces(ctrl_layers)
    _, out_bases_late = fit_subspaces(late_layers)

    # Stage 2: Causal necessity via ablation on held-out GA4 (default + inverted)
    print("\n--- Stage 2: Matched-rank ablation on held-out GA4 ---", flush=True)
    base_def, _ = score_teacher_forced_with_hooks(model, tok, device, ga4, "default", tid, fid, {}, args.batch_size)
    base_inv, _ = score_teacher_forced_with_hooks(model, tok, device, ga4, "inverted", tid, fid, {}, args.batch_size)

    def eval_ablation(bases_dict, label):
        hooks = {l: make_ablation_hook(b) for l, b in bases_dict.items()}
        ad, _ = score_teacher_forced_with_hooks(model, tok, device, ga4, "default", tid, fid, hooks, args.batch_size)
        ai, _ = score_teacher_forced_with_hooks(model, tok, device, ga4, "inverted", tid, fid, hooks, args.batch_size)
        print(f"  {label:30s}: def={ad:.3f}, inv={ai:.3f}", flush=True)
        return {"def": ad, "inv": ai}

    ablation_res = {"baseline": {"def": base_def, "inv": base_inv}}
    print(f"  {'baseline':30s}: def={base_def:.3f}, inv={base_inv:.3f}", flush=True)
    ablation_res["sem_core"] = eval_ablation(sem_bases_core, f"sem_core {sem_layers}")
    ablation_res["sem_ctrl"] = eval_ablation(sem_bases_ctrl, f"sem_ctrl {ctrl_layers}")
    ablation_res["out_late"] = eval_ablation(out_bases_late, f"out_late {late_layers}")

    # 3 random orthogonal controls at sem_layers
    d = H_def[0].shape[1]
    rand_defs, rand_invs = [], []
    for seed in (0, 1, 2):
        g = torch.Generator().manual_seed(seed)
        rb = {}
        for l in sem_layers:
            R = torch.randn(d, args.rank, generator=g)
            Q, _ = torch.linalg.qr(R)
            rb[l] = Q
        r_res = eval_ablation(rb, f"rand_orth_seed{seed} {sem_layers}")
        rand_defs.append(r_res["def"])
        rand_invs.append(r_res["inv"])
    ablation_res["rand_orth_mean"] = {
        "def": sum(rand_defs) / len(rand_defs),
        "inv": sum(rand_invs) / len(rand_invs),
    }

    # Stages 3-4: Cross-domain grafting (A3 exhaustive -> GA4 partial) on BOTH default & inverted schemas!
    print("\n--- Stages 3-4: Cross-domain grafting (A3 exh -> GA4 partial) ---", flush=True)
    ga4_partial = [r for r in ga4 if not r["gold"]["exhaustive"]]

    def eval_graft(layer_list, bases_dict, donor_exh: bool, label: str):
        hooks = {}
        for l in layer_list:
            P = bases_dict[l]
            # Donor mean projection from A3 (averaged over def+inv for semantic, or def for bool_out)
            h_a3 = 0.5 * (H_def[l][a3_mask] + H_inv[l][a3_mask]) if "sem" in label else H_def[l][a3_mask]
            mask = exh_mask[a3_mask] if donor_exh else (~exh_mask[a3_mask])
            donor_proj = h_a3[mask].mean(0) @ P  # [k]
            hooks[l] = make_graft_hook(P, donor_proj)
        # On GA4 partial prompts:
        #   default ("exhaustive"): original is FALSE; semantic graft of EXHAUSTIVE should flip to TRUE (margin > 0)
        #   inverted ("partial"):   original is TRUE;  semantic graft of EXHAUSTIVE should flip to FALSE (margin < 0)
        _, m_d = score_teacher_forced_with_hooks(model, tok, device, ga4_partial, "default", tid, fid, hooks, args.batch_size)
        _, m_i = score_teacher_forced_with_hooks(model, tok, device, ga4_partial, "inverted", tid, fid, hooks, args.batch_size)
        flip_def_to_true = float((m_d > 0).float().mean().item())
        flip_inv_to_false = float((m_i < 0).float().mean().item())
        print(f"  {label:30s}: def(false->true)={flip_def_to_true:.3f} | inv(true->false)={flip_inv_to_false:.3f}", flush=True)
        return {"def_flip_to_true": flip_def_to_true, "inv_flip_to_false": flip_inv_to_false}

    graft_res = {
        "sem_core_graft": eval_graft(sem_layers, sem_bases_core, True, f"sem_core {sem_layers}"),
        "sem_ctrl_graft": eval_graft(ctrl_layers, sem_bases_ctrl, True, f"sem_ctrl {ctrl_layers}"),
        "out_late_graft": eval_graft(late_layers, out_bases_late, True, f"out_late {late_layers}"),
    }

    out = {
        "config": {"rank": args.rank, "sem_layers": sem_layers, "ctrl_layers": ctrl_layers, "late_layers": late_layers},
        "decomposition": decomp,
        "ablation": ablation_res,
        "grafting": graft_res,
    }
    write_results(args.output, out)
    print("Saved Stages 2-4 results to", args.output, flush=True)


if __name__ == "__main__":
    main()
