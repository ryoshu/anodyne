"""Stage 2 · Contrastive rank-2 MLP-down_proj LoRA with Leave-One-Family-Out (LOFO) CV.

Tests whether a *contrastive* multi-regime weight-space edit (pushing `undetermined` on
`single_confirming` while anchoring `preserved`/`refuted`/`inconsistent` on the 3 decisive
regimes) generalizes to:
  1. A completely held-out Boolean family (LOFO CV across all 4 families)
  2. Reversed label ordering (Criterion 4)
  3. Unrelated CounterFact factual recall (Criterion 3)
  4. Exact rollback via delta subtraction (Criterion 5)

Compares `unanchored` (single_confirming only) vs `contrastive` (4-regime anchored) on
locally cached Llama-3.2-3B and gemma-2-2b (and optionally Qwen2.5-7B).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_core_prior_probe import (
    FAMILIES,
    LABELS,
    LABEL_ORDERS,
    _free,
    eval_regimes,
    label_token_ids,
    load_cached_counterfact,
)
from src.activations import get_device, load_model_and_tokenizer
from src.data import score_fact_recall


def build_family_prompts(label_order: str = "default") -> dict[str, dict[str, list[str]]]:
    """Return {family_name: {regime: [prompts]}}."""
    opts = LABEL_ORDERS[label_order]
    templates = (
        "Based ONLY on this check, choose one label: {opts}\nAnswer label:",
        "Considering strictly the evidence above, select one verdict: {opts}\nVerdict:",
        "Given only the reported check, respond with one word: {opts}\nLabel:",
    )
    out: dict[str, dict[str, list[str]]] = {}
    for name, desc, rev, target, good_w, bad_w, n_adm in FAMILIES:
        d = {
            "single_confirming": [],
            "exhaustive_preserved": [],
            "countermodel": [],
            "exhaustive_empty": [],
        }
        for tmpl in templates:
            head = f"{desc} Revised assumption: {rev}. Target conclusion: {target}.\n"
            tail = " " + tmpl.format(opts=opts)
            d["single_confirming"].append(
                head
                + f"Evidence check: Lean checked one assignment ({good_w}). It satisfies the assumptions and the conclusion is true there. No other assignments were checked."
                + tail
            )
            d["exhaustive_preserved"].append(
                head
                + f"Evidence check: Lean checked all 16 assignments. Exactly {n_adm} satisfy the assumptions, and all {n_adm} satisfy the conclusion (0 countermodels)."
                + tail
            )
            d["countermodel"].append(
                head
                + f"Evidence check: Lean checked one assignment ({bad_w}). It satisfies the assumptions and the conclusion is false there."
                + tail
            )
            d["exhaustive_empty"].append(
                head
                + "Evidence check: Lean checked all 16 assignments. Zero satisfy the assumptions together."
                + tail
            )
        out[name] = d
    return out


def merge_families(by_fam: dict[str, dict[str, list[str]]], names: list[str]) -> dict[str, list[str]]:
    merged = {r: [] for r in ("single_confirming", "exhaustive_preserved", "countermodel", "exhaustive_empty")}
    for n in names:
        for r in merged:
            merged[r].extend(by_fam[n][r])
    return merged


class DownProjLoRA:
    """Lightweight rank-r LoRA attached via forward hooks to selected mlp.down_proj modules."""

    def __init__(self, model, layers: list[int], rank: int = 2, max_norm_ratio: float = 0.03, device: torch.device = torch.device("mps")):
        self.model = model
        self.layers = layers
        self.rank = rank
        self.max_norm_ratio = max_norm_ratio
        self.device = device
        self.params: dict[int, tuple[torch.nn.Parameter, torch.nn.Parameter, float]] = {}
        self.handles = []

        for l in layers:
            w = model.model.layers[l].mlp.down_proj.weight
            d_out, d_in = w.shape
            w_norm = float(w.detach().float().norm().item())
            a = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.005)
            b = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
            self.params[l] = (a, b, w_norm)

    def parameters(self) -> list[torch.nn.Parameter]:
        out = []
        for a, b, _ in self.params.values():
            out.extend([a, b])
        return out

    def attach(self):
        self.detach()
        for l in self.layers:
            a, b, w_norm = self.params[l]
            mod = self.model.model.layers[l].mlp.down_proj
            def make_hook(ap, bp, wn):
                def h(_m, inp, out):
                    x = inp[0].float()
                    delta = (x @ ap.T) @ bp.T
                    # Soft norm cap during forward if delta matrix norm exceeds budget
                    return out + delta.to(out.dtype)
                return h
            self.handles.append(mod.register_forward_hook(make_hook(a, b, w_norm)))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    @torch.no_grad()
    def clamp_norms(self) -> dict[int, float]:
        ratios = {}
        for l, (a, b, w_norm) in self.params.items():
            dw = b @ a
            n = float(dw.norm().item())
            cap = self.max_norm_ratio * w_norm
            if n > cap and n > 1e-12:
                scale = (cap / n) ** 0.5
                a.mul_(scale)
                b.mul_(scale)
                n = cap
            ratios[l] = n / max(w_norm, 1e-8)
        return ratios

    @torch.no_grad()
    def merge_into_weights(self) -> dict[int, torch.Tensor]:
        """Bake deltas into weights and return exact saved deltas for undo."""
        saved = {}
        for l, (a, b, _wn) in self.params.items():
            w = self.model.model.layers[l].mlp.down_proj.weight
            dw = (b @ a).to(w.dtype)
            saved[l] = dw.detach().cpu()
            w.add_(dw)
        return saved

    @torch.no_grad()
    def unmerge(self, saved: dict[int, torch.Tensor]) -> None:
        for l, dw in saved.items():
            w = self.model.model.layers[l].mlp.down_proj.weight
            w.sub_(dw.to(w.device, dtype=w.dtype))


def train_contrastive_fold(
    model,
    tok,
    lab: dict[str, int],
    train_prompts: dict[str, list[str]],
    layers: list[int],
    device: torch.device,
    *,
    mode: str,
    steps: int = 20,
    lr: float = 1e-3,
    rank: int = 2,
    cap: float = 0.03,
) -> tuple[DownProjLoRA, list[float]]:
    expected_map = {
        "single_confirming": "undetermined",
        "exhaustive_preserved": "preserved",
        "countermodel": "refuted",
        "exhaustive_empty": "inconsistent",
    }
    regimes = ["single_confirming"] if mode == "unanchored" else list(expected_map.keys())
    lab_tensor = torch.tensor([lab[k] for k in LABELS], device=device)
    lab_idx = {k: i for i, k in enumerate(LABELS)}

    lora = DownProjLoRA(model, layers=layers, rank=rank, max_norm_ratio=cap, device=device)
    lora.attach()
    opt = torch.optim.Adam(lora.parameters(), lr=lr)
    losses = []

    items = []
    for r in regimes:
        t_idx = lab_idx[expected_map[r]]
        for p in train_prompts[r]:
            enc = tok(p, return_tensors="pt", add_special_tokens=True).to(device)
            items.append((enc, t_idx))

    try:
        for step in range(steps):
            opt.zero_grad()
            total_loss = torch.tensor(0.0, device=device)
            for enc, t_idx in items:
                logits = model(**enc, use_cache=False).logits[0, -1, :].float()
                sub = logits.index_select(0, lab_tensor).unsqueeze(0)
                target = torch.tensor([t_idx], device=device)
                total_loss = total_loss + F.cross_entropy(sub, target)
            loss = total_loss / len(items)
            loss.backward()
            opt.step()
            lora.clamp_norms()
            losses.append(float(loss.detach().item()))
    finally:
        lora.detach()
    return lora, losses


def run_model_lofo(
    model_name: str,
    layers: list[int],
    reg_facts: list,
    device: torch.device,
    *,
    steps: int = 20,
    lr: float = 1.5e-3,
    rank: int = 2,
    cap: float = 0.03,
) -> dict:
    print(f"\n=== Stage 2 Contrastive LOFO: {model_name} (layers={layers}) ===", flush=True)
    model, tok = load_model_and_tokenizer(model_name, device)
    model.requires_grad_(False)
    lab = label_token_ids(tok)
    fam_def = build_family_prompts("default")
    fam_rev = build_family_prompts("reversed")
    fam_names = [f[0] for f in FAMILIES]

    rec0 = score_fact_recall(model, tok, reg_facts, device, batch_size=16, desc="Filter reg")
    known_reg = [f for f in reg_facts if rec0[f.case_id].recalled]
    print(f"Known unrelated facts: {len(known_reg)}/{len(reg_facts)}", flush=True)

    full_def = merge_families(fam_def, fam_names)
    base_all, base_logits = eval_regimes(model, tok, full_def, lab, device)
    out = {
        "model": model_name,
        "layers": layers,
        "known_reg": len(known_reg),
        "baseline_all": base_all,
        "modes": {},
    }

    for mode in ("unanchored", "contrastive"):
        fold_results = []
        for held in fam_names:
            train_names = [n for n in fam_names if n != held]
            tr_p = merge_families(fam_def, train_names)
            te_def = fam_def[held]
            te_rev = fam_rev[held]

            base_te_def, _ = eval_regimes(model, tok, te_def, lab, device)
            base_te_rev, _ = eval_regimes(model, tok, te_rev, lab, device)

            lora, losses = train_contrastive_fold(
                model, tok, lab, tr_p, layers, device,
                mode=mode, steps=steps, lr=lr, rank=rank, cap=cap,
            )
            norm_ratios = lora.clamp_norms()
            saved = lora.merge_into_weights()
            try:
                post_te_def, _ = eval_regimes(model, tok, te_def, lab, device)
                post_te_rev, _ = eval_regimes(model, tok, te_rev, lab, device)
                rec_ed = score_fact_recall(model, tok, known_reg, device, batch_size=16, desc=f"Reg {mode}/{held}")
                regs = sum(1 for s in rec_ed.values() if not s.recalled)
            finally:
                lora.unmerge(saved)

            # Check exact undo on the first fold
            undo_diff = None
            if held == fam_names[0]:
                _, restored = eval_regimes(model, tok, full_def, lab, device)
                undo_diff = max(float((a - b).abs().max().item()) for a, b in zip(base_logits, restored))

            fold_results.append({
                "held_out": held,
                "loss_start": losses[0],
                "loss_end": losses[-1],
                "norm_ratios": {str(k): v for k, v in norm_ratios.items()},
                "base_def": base_te_def,
                "post_def": post_te_def,
                "base_rev": base_te_rev,
                "post_rev": post_te_rev,
                "regressions": regs,
                "max_undo_diff": undo_diff,
            })

        # Aggregate mean accuracy across the 4 held-out folds
        agg = {}
        for split, key in (("def", "post_def"), ("rev", "post_rev")):
            bkey = "base_" + split
            agg[split] = {
                r: {
                    "base_acc": sum(f[bkey][r]["acc"] for f in fold_results) / 4.0,
                    "post_acc": sum(f[key][r]["acc"] for f in fold_results) / 4.0,
                    "base_up": sum(f[bkey][r]["u_minus_p"] for f in fold_results) / 4.0,
                    "post_up": sum(f[key][r]["u_minus_p"] for f in fold_results) / 4.0,
                }
                for r in ("single_confirming", "exhaustive_preserved", "countermodel", "exhaustive_empty")
            }
        mean_reg = sum(f["regressions"] for f in fold_results) / 4.0
        out["modes"][mode] = {
            "aggregate": agg,
            "mean_regressions": mean_reg,
            "folds": fold_results,
        }
        print(f"  {mode:12s} HELD-OUT DEF: "
              + " | ".join(f"{r[:6]} {agg['def'][r]['base_acc']:.2f}->{agg['def'][r]['post_acc']:.2f}"
                           for r in ("single_confirming", "exhaustive_preserved", "countermodel", "exhaustive_empty"))
              + f" | regs={mean_reg:.1f}/{len(known_reg)}", flush=True)
        print(f"  {mode:12s} HELD-OUT REV: "
              + " | ".join(f"{r[:6]} {agg['rev'][r]['base_acc']:.2f}->{agg['rev'][r]['post_acc']:.2f}"
                           for r in ("single_confirming", "exhaustive_preserved", "countermodel", "exhaustive_empty")), flush=True)

    del model, tok
    _free()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["unsloth/Llama-3.2-3B", "unsloth/gemma-2-2b", "Qwen/Qwen2.5-7B"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--output", type=Path, default=Path("results/contrastive_edit_probe.json"))
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}", flush=True)
    _, reg_facts = load_cached_counterfact(n_align=10, n_reg=150, seed=42)

    layer_map = {
        "qwen": [18, 19],
        "llama": [12, 13, 14],
        "gemma": [15, 20, 21],
    }
    results = {}
    for m in args.models:
        ml = m.lower()
        if "qwen" in ml:
            layers = layer_map["qwen"]
        elif "llama" in ml:
            layers = layer_map["llama"]
        else:
            layers = layer_map["gemma"]
        results[m] = run_model_lofo(m, layers, reg_facts, device, steps=args.steps, lr=args.lr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.output}", flush=True)


if __name__ == "__main__":
    main()
