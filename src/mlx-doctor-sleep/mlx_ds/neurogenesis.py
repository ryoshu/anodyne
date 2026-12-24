"""Phase 2 · Capacity-Gated Routed Neurogenesis (SVD-LoRA tiers) & Active LRU Forgetting in MLX."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import numpy as np

from .adapters import FrozenLoRATier, ParallelMemoryBlock, TierRouter
from .covariance import Float64CovarianceState
from .trace_store import Rank1TraceStore


def freeze_active_to_tier(
    blocks: dict[int, ParallelMemoryBlock],
    cov_states: dict[int, Float64CovarianceState],
    router: TierRouter,
    entry_keys: Sequence[np.ndarray],
    rank: int = 128,
) -> FrozenLoRATier:
    """Truncated SVD of each layer's active_delta -> FrozenLoRATier, then zero buffer & reset P_t."""
    tier_id = len(router.tiers)
    b_mats: dict[int, mx.array] = {}
    a_mats: dict[int, mx.array] = {}

    for l, blk in sorted(blocks.items()):
        dw = np.array(blk.active_delta.astype(mx.float32))  # [d, d]
        u, s, vt = np.linalg.svd(dw, full_matrices=False)
        r = min(rank, len(s))
        sqrt_s = np.sqrt(np.maximum(s[:r], 0.0))
        b_np = (u[:, :r] * sqrt_s[None, :]).astype(np.float16)  # [d, r]
        a_np = (sqrt_s[:, None] * vt[:r, :]).astype(np.float16)  # [r, d]
        b_mats[l] = mx.array(b_np)
        a_mats[l] = mx.array(a_np)
        mx.eval(b_mats[l], a_mats[l])

        # Reset active buffer and covariance state
        blk.active_delta = mx.zeros((blk.d_model, blk.d_model), dtype=mx.float16)
        mx.eval(blk.active_delta)
        cov_states[l].reset()

    if len(entry_keys) > 0:
        kb = np.stack(entry_keys, axis=0).astype(np.float32)
        kb = kb / (np.linalg.norm(kb, axis=-1, keepdims=True) + 1e-12)
    else:
        d = next(iter(blocks.values())).d_model
        kb = np.zeros((0, d), dtype=np.float32)

    tier = FrozenLoRATier(tier_id=tier_id, key_bank=kb, b_mats=b_mats, a_mats=a_mats)
    router.tiers.append(tier)
    router.reset_prompt()
    return tier


def save_tiers(tiers: Sequence[FrozenLoRATier], save_dir: Path) -> int:
    """Persist frozen SVD-LoRA tiers to disk as .safetensors + meta.json; returns bytes written."""
    save_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, mx.array] = {}
    meta = []
    for t in tiers:
        tensors[f"tier.{t.tier_id}.key_bank"] = mx.array(t.key_bank)
        layers = sorted(t.b_mats)
        for l in layers:
            tensors[f"tier.{t.tier_id}.L{l}.B"] = t.b_mats[l]
            tensors[f"tier.{t.tier_id}.L{l}.A"] = t.a_mats[l]
        meta.append({"tier_id": t.tier_id, "n_keys": int(t.key_bank.shape[0]), "layers": layers})
    st_path = save_dir / "tiers.safetensors"
    mx.save_safetensors(str(st_path), tensors)
    (save_dir / "tiers_meta.json").write_text(json.dumps(meta, indent=2))
    return st_path.stat().st_size


def load_tiers(save_dir: Path, router: TierRouter) -> list[FrozenLoRATier]:
    """Load persisted SVD-LoRA tiers into `router.tiers`."""
    meta = json.loads((save_dir / "tiers_meta.json").read_text())
    tensors = mx.load(str(save_dir / "tiers.safetensors"))
    loaded = []
    for item in meta:
        tid = int(item["tier_id"])
        kb = np.array(tensors[f"tier.{tid}.key_bank"].astype(mx.float32))
        b_mats = {int(l): tensors[f"tier.{tid}.L{l}.B"] for l in item["layers"]}
        a_mats = {int(l): tensors[f"tier.{tid}.L{l}.A"] for l in item["layers"]}
        loaded.append(FrozenLoRATier(tier_id=tid, key_bank=kb, b_mats=b_mats, a_mats=a_mats))
    router.tiers = loaded
    router.reset_prompt()
    return loaded


@dataclass
class EvictionStats:
    n_requested: int
    n_downdated: int
    n_guard_skips: int
    n_traces_subtracted: int


def batched_lru_evict(
    blocks: dict[int, ParallelMemoryBlock],
    cov_states: dict[int, Float64CovarianceState],
    trace_store: Rank1TraceStore,
    evict_ids: Sequence[int],
    alpha: float = 1.0,
) -> EvictionStats:
    """Guarded float64 SM downdating + explicit fp16 rank-1 trace subtraction from active_delta."""
    n_down, n_skip, n_sub = 0, 0, 0
    for eid in evict_ids:
        for l, cs in cov_states.items():
            r = cs.downdate(eid, alpha=alpha)
            if r.applied:
                n_down += 1
            elif r.reason == "guard_skip":
                n_skip += 1
        factors = trace_store.pop(eid)
        if factors is not None:
            for l, (b, a) in factors.items():
                blocks[l].sub_rank1(b, a)
            n_sub += 1
    return EvictionStats(
        n_requested=len(evict_ids),
        n_downdated=n_down,
        n_guard_skips=n_skip,
        n_traces_subtracted=n_sub,
    )
