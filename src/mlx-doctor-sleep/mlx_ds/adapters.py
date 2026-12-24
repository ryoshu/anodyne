"""Parallel residual-stream memory adapters for frozen 4-bit MoE cores in MLX."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .covariance import Float64CovarianceState, SpectralGauge
from .trace_store import Rank1TraceStore


@dataclass
class FrozenLoRATier:
    """Frozen rank-r fp16 SVD-LoRA memory tier (~5.2 MB across 5 layers at d=2048, r=128)."""

    tier_id: int
    key_bank: np.ndarray  # [N_keys, d] L2-normalized float32 entry-layer keys
    b_mats: dict[int, mx.array]  # layer -> [d, r] float16
    a_mats: dict[int, mx.array]  # layer -> [r, d] float16


class TierRouter:
    """Prompt-locked KV-cache-safe cosine router shared across all ParallelMemoryBlocks.

    Supports mean-centering (`key_mean`) to remove residual-stream anisotropy before L2 norm.
    """

    def __init__(self, threshold: float = 0.85, key_mean: np.ndarray | None = None):
        self.threshold = float(threshold)
        self.key_mean = None if key_mean is None else np.asarray(key_mean, dtype=np.float32)
        self.tiers: list[FrozenLoRATier] = []
        self.pinned_tier_id: int | None = None
        self.tiers_enabled: bool = True
        self.active_enabled: bool = True
        self.total_prefills: int = 0
        self.total_abstains: int = 0

    def reset_prompt(self) -> None:
        self.pinned_tier_id = None

    def get_tier(self, tid: int) -> FrozenLoRATier | None:
        for tier in self.tiers:
            if tier.tier_id == tid:
                return tier
        return None

    def normalize_keys(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float32)
        if self.key_mean is not None:
            x = x - self.key_mean
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)

    def route_prefill(self, x_entry: mx.array) -> int | None:
        """Compute max cosine similarity over prompt tokens on prefill and pin tier for decode."""
        if not self.tiers_enabled or not self.tiers:
            self.pinned_tier_id = None
            return None
        self.total_prefills += 1
        x_np = np.array(x_entry.astype(mx.float32))[0]  # [seq_len, d]
        if x_np.shape[0] > 1:
            x_np = x_np[1:]  # Skip position-0 attention sink token to prevent false routing
        x_norm = self.normalize_keys(x_np)

        best_tid = None
        best_sim = -1.0
        for tier in self.tiers:
            if tier.key_bank.shape[0] == 0:
                continue
            sims = x_norm @ tier.key_bank.T  # [seq_len, N_keys]
            m = float(sims.max())
            if m > best_sim:
                best_sim = m
                best_tid = tier.tier_id

        if best_sim >= self.threshold:
            self.pinned_tier_id = best_tid
        else:
            self.pinned_tier_id = None
            self.total_abstains += 1
        return self.pinned_tier_id


class ParallelMemoryBlock(nn.Module):
    """Wraps a frozen 4-bit MoE block with an additive fp16 Wake/Sleep buffer + routed SVD tiers."""

    def __init__(self, base_mlp: nn.Module, layer_idx: int, d_model: int, router: TierRouter, is_entry: bool = False):
        super().__init__()
        self.base_mlp = base_mlp
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self._router = router
        self._is_entry = bool(is_entry)

        # Persistent active Wake/Sleep delta buffer [d_model, d_model] fp16 (8 MB at d=2048)
        self.active_delta = mx.zeros((d_model, d_model), dtype=mx.float16)

        # Temporary trainable LoRA adapters (None outside Wake/Sleep steps)
        self.lora_a: mx.array | None = None
        self.lora_b: mx.array | None = None

        # Input capture for covariance / key extraction
        self.capture_inputs: bool = False
        self.last_input: mx.array | None = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.capture_inputs:
            self.last_input = x

        # Prompt-locked routing on prefill (seq_len > 1) at entry layer
        if self._is_entry and x.shape[1] > 1:
            self._router.route_prefill(x)

        out = self.base_mlp(x)

        if self._router.active_enabled:
            out = out + (x.astype(mx.float16) @ self.active_delta.T).astype(out.dtype)

        if self.lora_a is not None and self.lora_b is not None:
            delta = (x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T
            out = out + delta.astype(out.dtype)

        tid = self._router.pinned_tier_id
        if self._router.tiers_enabled and tid is not None:
            tier = self._router.get_tier(tid)
            if tier is not None:
                a_m = tier.a_mats[self.layer_idx]
                b_m = tier.b_mats[self.layer_idx]
                t_out = (x.astype(mx.float16) @ a_m.T) @ b_m.T
                out = out + t_out.astype(out.dtype)

        return out

    def add_delta(self, dw_f32: np.ndarray, max_norm: float | None = None) -> np.ndarray:
        """Add [d, d] float32 delta into active_delta with optional Frobenius norm cap."""
        dw = np.asarray(dw_f32, dtype=np.float32)
        if max_norm is not None:
            nrm = float(np.linalg.norm(dw))
            if nrm > max_norm and nrm > 0:
                dw = dw * (max_norm / nrm)
        self.active_delta = (self.active_delta.astype(mx.float32) + mx.array(dw)).astype(mx.float16)
        mx.eval(self.active_delta)
        return dw

    def sub_rank1(self, b: np.ndarray, a: np.ndarray) -> None:
        """Subtract rank-1 outer product b @ a from active_delta (for active LRU eviction)."""
        dw = b.astype(np.float32) @ a.astype(np.float32)
        self.active_delta = (self.active_delta.astype(mx.float32) - mx.array(dw)).astype(mx.float16)
        mx.eval(self.active_delta)


def install_memory_blocks(
    model,
    layers: Sequence[int] = (12, 13, 14, 15, 16),
    d_model: int = 2048,
    tier_threshold: float = 0.85,
) -> tuple[dict[int, ParallelMemoryBlock], TierRouter]:
    """Freeze all base 4-bit weights and wrap `layers` with ParallelMemoryBlock."""
    model.freeze()
    router = TierRouter(threshold=tier_threshold)
    blocks: dict[int, ParallelMemoryBlock] = {}
    for idx, l in enumerate(layers):
        blk = ParallelMemoryBlock(
            base_mlp=model.model.layers[l].mlp,
            layer_idx=l,
            d_model=d_model,
            router=router,
            is_entry=(idx == 0),
        )
        blk.freeze()
        model.model.layers[l].mlp = blk
        blocks[l] = blk
    return blocks, router


def set_memory_mode(router: TierRouter, *, active_enabled: bool = True, tiers_enabled: bool = True) -> None:
    router.active_enabled = active_enabled
    router.tiers_enabled = tiers_enabled
    router.reset_prompt()


def find_last_subject_token_idx(tokenizer, prompt: str, subject: str) -> int:
    ids = tokenizer.encode(prompt)
    pos = prompt.find(subject)
    if pos == -1:
        return len(ids) - 1
    prefix = prompt[: pos + len(subject)]
    p_ids = tokenizer.encode(prefix)
    return min(max(len(p_ids) - 1, 0), len(ids) - 1)


def first_target_token_id(tokenizer, target_str: str) -> int:
    text = target_str if target_str.startswith(" ") else " " + target_str
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(target_str, add_special_tokens=False)
    return int(ids[0])


@dataclass
class WakeStepResult:
    edit_id: int
    r_c_mean: float
    entry_key: np.ndarray
    layer_keys: dict[int, np.ndarray]
    loss_before: float
    loss_after: float
    factors: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def train_wake_step(
    model,
    tokenizer,
    blocks: dict[int, ParallelMemoryBlock],
    prompt: str,
    subject: str,
    target_str: str,
    cov_states: dict[int, Float64CovarianceState],
    gauges: dict[int, SpectralGauge],
    edit_id: int,
    steps: int = 5,
    lr: float = 4e-3,
    max_norm: float = 0.5,
    sm_weight: float = 0.01,
    trace_store: Rank1TraceStore | None = None,
) -> WakeStepResult:
    """Online C^{-1}-LoRA Wake step: fix a_l = P_inv k_l / ||P_inv k_l||, optimize b_l (rank-1)."""
    layers = sorted(blocks)
    ids = tokenizer.encode(prompt)
    orig_len = len(ids)
    subj_idx = find_last_subject_token_idx(tokenizer, prompt, subject)
    target_id = first_target_token_id(tokenizer, target_str)
    # Right-pad to >=16 tokens so MLX never dispatches the non-VJP vector SDPA kernel;
    # causal attention guarantees token (orig_len - 1) is mathematically identical.
    pad_tok = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    padded_ids = ids + [pad_tok] * max(0, 16 - orig_len)
    x_in = mx.array([padded_ids])

    # 1. Capture pre-MLP residual stream keys at last subject token
    for l in layers:
        blocks[l].capture_inputs = True
    _ = model(x_in)
    mx.eval(*[blocks[l].last_input for l in layers])
    keys: dict[int, np.ndarray] = {}
    for l in layers:
        inp = np.array(blocks[l].last_input.astype(mx.float32))[0]
        keys[l] = inp[min(subj_idx, inp.shape[0] - 1)].copy()
        blocks[l].capture_inputs = False
        blocks[l].last_input = None

    # 2. Preconditioned rank-1 row a_l = P_inv k_l normalized so a_l @ k_l = 1 (or unit norm)
    r_c_vals = [gauges[l].score(keys[l]) for l in layers]
    a_vecs: dict[int, np.ndarray] = {}
    for l in layers:
        pk = cov_states[l].project(keys[l])
        pk_norm = float(np.linalg.norm(pk)) + 1e-12
        a_vecs[l] = (pk / pk_norm).astype(np.float32)
        blocks[l].lora_a = mx.array(a_vecs[l][None, :])  # frozen [1, d]
        blocks[l].lora_b = mx.zeros((blocks[l].d_model, 1), dtype=mx.float32)
        blocks[l].freeze()
        blocks[l].unfreeze(keys=["lora_b"], recurse=False)

    def loss_fn(m):
        logits = m(x_in)[0, orig_len - 1, :].astype(mx.float32)
        return nn.losses.cross_entropy(logits[None, :], mx.array([target_id]), reduction="mean")

    opt = optim.Adam(learning_rate=lr)
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    loss_before, loss_after = 0.0, 0.0
    for s in range(steps):
        val, grads = loss_and_grad(model)
        opt.update(model, grads)
        mx.eval(val, model.trainable_parameters())
        if s == 0:
            loss_before = float(val.item())
        loss_after = float(val.item())

    # 3. Merge rank-1 b_l @ a_l into active_delta, update float64 C^{-1}, store trace
    factors: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for l in layers:
        b_np = np.array(blocks[l].lora_b.astype(mx.float32))  # [d, 1]
        a_np = a_vecs[l][None, :]  # [1, d]
        dw = b_np @ a_np
        dw_capped = blocks[l].add_delta(dw, max_norm=max_norm)
        # Re-scale b_np if norm cap fired so trace matches applied delta exactly
        raw_nrm = float(np.linalg.norm(dw))
        cap_nrm = float(np.linalg.norm(dw_capped))
        scale = (cap_nrm / raw_nrm) if raw_nrm > 1e-12 else 1.0
        factors[l] = (b_np * scale, a_np)

        blocks[l].lora_a = None
        blocks[l].lora_b = None
        blocks[l].freeze()
        cov_states[l].update(keys[l], weight=sm_weight, key_id=edit_id)

    if trace_store is not None:
        trace_store.put(edit_id, factors)

    return WakeStepResult(
        edit_id=edit_id,
        r_c_mean=float(sum(r_c_vals) / len(r_c_vals)),
        entry_key=keys[layers[0]],
        layer_keys=keys,
        loss_before=loss_before,
        loss_after=loss_after,
        factors=factors,
    )


def run_sleep_sft(
    model,
    blocks: dict[int, ParallelMemoryBlock],
    sft_chunks: Sequence[list[int]],
    steps: int = 50,
    rank: int = 8,
    lr: float = 2e-4,
    chunk_offset: int = 0,
    seed: int = 42,
    router: TierRouter | None = None,
    use_kl_distill: bool = True,
    protect_keys: dict[int, list[np.ndarray]] | None = None,
) -> float:
    """Unlabeled rank-8 LoRA Sleep consolidation merged into active_delta (C^{-1} untouched).

    When `use_kl_distill=True` and `router` is provided, minimizes KL(p_core || p_curr)
    against the frozen B0 Cognitive Core on unlabeled chunks—healing Wake-induced fluency
    drift without re-learning stripped encyclopedic trivia or overwriting Wake facts.
    """
    mx.random.seed(seed)
    layers = sorted(blocks)
    n_chunks = len(sft_chunks)

    # Precompute frozen-core teacher log-probs on the selected chunks when KL-distilling
    teacher_probs: list[mx.array] | None = None
    if use_kl_distill and router is not None:
        prev_active, prev_tiers = router.active_enabled, router.tiers_enabled
        router.active_enabled = False
        router.tiers_enabled = False
        teacher_probs = []
        for s in range(steps):
            inp = mx.array([sft_chunks[(chunk_offset + s) % n_chunks]])
            logits0 = model(inp)[:, :-1, :].astype(mx.float32)
            # Top-k or full softmax teacher probabilities (detached)
            p0 = mx.softmax(logits0, axis=-1)
            mx.eval(p0)
            teacher_probs.append(mx.stop_gradient(p0))
        router.active_enabled = prev_active
        router.tiers_enabled = prev_tiers

    for l in layers:
        d = blocks[l].d_model
        blocks[l].lora_a = mx.random.normal((rank, d), dtype=mx.float32) * 0.01
        blocks[l].lora_b = mx.zeros((d, rank), dtype=mx.float32)
        blocks[l].freeze()
        blocks[l].unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    opt = optim.AdamW(learning_rate=lr)

    def ce_loss_fn(m, inp):
        logits = m(inp)[:, :-1, :].astype(mx.float32)
        targets = inp[:, 1:]
        return nn.losses.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="mean")

    def kl_loss_fn(m, inp, p0):
        logits = m(inp)[:, :-1, :].astype(mx.float32)
        log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return -mx.mean(mx.sum(p0 * log_p, axis=-1))

    ce_and_grad = nn.value_and_grad(model, ce_loss_fn)
    kl_and_grad = nn.value_and_grad(model, kl_loss_fn)
    last_loss = 0.0
    for s in range(steps):
        inp = mx.array([sft_chunks[(chunk_offset + s) % n_chunks]])
        if teacher_probs is not None:
            val, grads = kl_and_grad(model, inp, teacher_probs[s])
        else:
            val, grads = ce_and_grad(model, inp)
        opt.update(model, grads)
        mx.eval(val, model.trainable_parameters())
        last_loss = float(val.item())

    for l in layers:
        dw = np.array((blocks[l].lora_b @ blocks[l].lora_a).astype(mx.float32))
        if protect_keys is not None and l in protect_keys and len(protect_keys[l]) > 0:
            # Project Sleep delta into orthogonal complement of active Wake keys: dw (I - Q Q^T)
            k_mat = np.stack(protect_keys[l], axis=1).astype(np.float64)  # [d, N]
            q, _ = np.linalg.qr(k_mat, mode="reduced")  # [d, min(d, N)]
            dw64 = dw.astype(np.float64)
            dw = (dw64 - (dw64 @ q) @ q.T).astype(np.float32)
        blocks[l].add_delta(dw, max_norm=None)
        blocks[l].lora_a = None
        blocks[l].lora_b = None
        blocks[l].freeze()

    return last_loss
