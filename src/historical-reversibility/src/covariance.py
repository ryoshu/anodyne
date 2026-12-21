"""WikiText-2 key covariance, CPU float64 P_inv, guarded SM downdating, and R_C spectral gauge."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
from typing import Sequence

import torch
from datasets import load_dataset
from tqdm import tqdm

# Single shared CPU float32 staging buffer (reused in-place across layers to avoid
# allocating 536 MB float64 + 268 MB float32 temporaries on every Sherman-Morrison step).
_CPU_STAGING_F32: dict[tuple[int, int], torch.Tensor] = {}


def clear_device_cache(device: torch.device | None = None) -> None:
    """Release Python references and empty MPS/CUDA allocator caches."""
    gc.collect()
    if device is None:
        return
    if device.type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def compute_or_load_key_covariance(
    model,
    tokenizer,
    layers: Sequence[int],
    device: torch.device,
    cache_dir: Path,
    fallback_cache_dir: Path | None = None,
    n_tokens: int = 10_000,
    seq_len: int = 256,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    revision: str | None = None,
) -> dict[int, torch.Tensor]:
    """Compute or load empirical uncentered covariance C = E[k k^T] of MLP down_proj inputs.

    Loads per-layer from `cache_dir` or `fallback_cache_dir` when present, and only runs
    forward passes for any missing layers (e.g., layers 4-5 or 11-20 when 6-10 are cached).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    covs: dict[int, torch.Tensor] = {}
    missing_layers: list[int] = []

    for l in layers:
        p = cache_dir / f"cov_layer_{l}.pt"
        if p.exists():
            covs[l] = torch.load(p, map_location="cpu", weights_only=True)
            continue
        if fallback_cache_dir is not None:
            fb_p = fallback_cache_dir / f"cov_layer_{l}.pt"
            if fb_p.exists():
                covs[l] = torch.load(fb_p, map_location="cpu", weights_only=True)
                continue
        missing_layers.append(l)

    if not missing_layers:
        return covs

    ds = load_dataset(dataset_name, dataset_config, split="train", revision=revision)
    texts = [row["text"] for row in ds if row["text"].strip()]

    d_ff = model.model.layers[missing_layers[0]].mlp.down_proj.in_features
    acc: dict[int, torch.Tensor] = {l: torch.zeros((d_ff, d_ff), dtype=torch.float64) for l in missing_layers}
    total_tokens = 0
    token_digest = hashlib.sha256()
    handles = []

    def make_cov_hook(layer_idx: int):
        def hook(_module, inp, _output):
            k = inp[0].detach().float().reshape(-1, d_ff).cpu().to(torch.float64)
            acc[layer_idx].addmm_(k.T, k)

        return hook

    for l in missing_layers:
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_cov_hook(l)))

    try:
        pbar = tqdm(total=n_tokens, desc=f"Computing MLP key covariance (layers {missing_layers})")
        for text in texts:
            if total_tokens >= n_tokens:
                break
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=seq_len,
                add_special_tokens=True,
            )
            n_tok = int(enc["input_ids"].shape[1])
            if n_tok < 8:
                continue
            token_digest.update(json.dumps(enc["input_ids"].tolist(), separators=(",", ":")).encode())
            token_digest.update(b"\n")
            model(**enc.to(device), use_cache=False)
            total_tokens += n_tok
            pbar.update(n_tok)
        pbar.close()
    finally:
        for h in handles:
            h.remove()
        clear_device_cache(device)

    if total_tokens < n_tokens:
        raise ValueError(f"Only {total_tokens} calibration tokens for requested {n_tokens}")

    calibration = {
        "dataset": dataset_name, "configuration": dataset_config, "split": "train",
        "requested_revision": revision, "requested_tokens": n_tokens, "actual_tokens": total_tokens,
        "sequence_length": seq_len, "tokens_sha256": token_digest.hexdigest(),
    }
    for l in missing_layers:
        cov = (acc[l] / max(total_tokens, 1)).to(torch.float32)
        path = cache_dir / f"cov_layer_{l}.pt"
        torch.save(cov, path)
        path.with_suffix(".json").write_text(json.dumps(calibration, indent=2) + "\n")
        covs[l] = cov
    return covs


@dataclass
class ActiveKey:
    """Stored key record for exact guarded Sherman-Morrison downdating."""

    key_id: int
    vector: torch.Tensor       # (d_in,) float64 CPU — exact vector added to P_inv
    unit_vector: torch.Tensor  # (d_in,) float64 CPU — L2-normalized for cosine matching
    weight: float
    active: bool = True
    meta: str = ""


@dataclass
class DowndateResult:
    matched_ids: list[int]
    downdated_ids: list[int]
    skipped_guard_ids: list[int]
    max_cos: float
    min_denom: float | None


class Float64CovarianceState:
    """CPU float64 inverse-covariance operator P_beta with exact SM updates & guarded downdates.

    Maintains `p_inv` in float64 on CPU (avoiding MPS float64 absence and float32 cancellation
    drift on 8192x8192 matrices) and lazily serves a trace-normalized float32 view on `device`.
    """

    def __init__(
        self,
        cov: torch.Tensor,
        ridge_lambda: float = 1e-1,
        beta: float = 1.0,
        track_keys: bool = False,
        p_inv_init: torch.Tensor | None = None,
    ) -> None:
        self.d_in = int(cov.shape[0])
        self.ridge_lambda = float(ridge_lambda)
        self.beta = float(beta)
        self.track_keys = bool(track_keys)

        c64 = cov.detach().cpu().to(torch.float64)
        c64 = 0.5 * (c64 + c64.T)
        mean_diag = float(torch.diag(c64).mean().item())
        self.reg = self.ridge_lambda * max(mean_diag, 1e-6)

        if p_inv_init is not None:
            del c64
            self.p_inv = p_inv_init.detach().cpu().to(torch.float64).clone()
        else:
            mat = c64 + self.reg * torch.eye(self.d_in, dtype=torch.float64)
            del c64
            if abs(self.beta - 1.0) < 1e-9:
                p_inv = torch.linalg.inv(mat)
            else:
                evals, evecs = torch.linalg.eigh(mat)
                p_inv = (evecs * evals.clamp_min(1e-12).pow(-self.beta).unsqueeze(0)) @ evecs.T
                del evals, evecs
            del mat
            self.p_inv = 0.5 * (p_inv + p_inv.T)
            del p_inv

        self._active_by_id: dict[int, ActiveKey] = {}
        self._next_key_id = 0
        self._cached_device: torch.device | None = None
        self._cached_op: torch.Tensor | None = None
        self._dirty = True
        self.n_updates = 0
        self.n_downdates = 0
        self.n_guard_skips = 0

    @property
    def active_keys(self) -> list[ActiveKey]:
        return [ak for ak in self._active_by_id.values() if ak.active]

    @torch.no_grad()
    def device_op(self, device: torch.device) -> torch.Tensor:
        """Return trace-normalized float32 operator on `device` using zero-churn in-place copies."""
        if self._dirty or self._cached_op is None or self._cached_device != device:
            scale = max(float(torch.diag(self.p_inv).mean().item()), 1e-12)
            shape = (self.d_in, self.d_in)
            staging = _CPU_STAGING_F32.get(shape)
            if staging is None:
                staging = torch.empty(shape, dtype=torch.float32, device="cpu")
                _CPU_STAGING_F32[shape] = staging
            staging.copy_(self.p_inv)
            staging.mul_(1.0 / scale)

            if self._cached_op is None or self._cached_device != device:
                self._cached_op = torch.empty(shape, dtype=torch.float32, device=device)
                self._cached_device = device
            self._cached_op.copy_(staging)
            self._dirty = False
        return self._cached_op

    def drop_device_cache(self) -> None:
        """Drop only the device-side float32 operator cache; lazily rebuilt on next Wake."""
        self._cached_op = None
        self._cached_device = None
        self._dirty = True

    def release(self) -> None:
        """Explicitly drop large CPU/MPS buffers to prevent peak memory overlap."""
        self.drop_device_cache()
        self._active_by_id.clear()
        self.p_inv = torch.empty(0, dtype=torch.float64)

    @torch.no_grad()
    def preview_downdate_by_ids(
        self,
        key_ids: Sequence[int],
        guard_eps: float = 1e-6,
        damping_alpha: float = 1.0,
    ) -> tuple[torch.Tensor, DowndateResult]:
        """Compute guarded SM downdate on a single-layer clone without mutating live state."""
        p_inv = self.p_inv.clone()
        matched_ids: list[int] = []
        downdated_ids: list[int] = []
        skipped_guard_ids: list[int] = []
        min_denom: float | None = None
        alpha = float(damping_alpha)
        for kid in key_ids:
            ak = self._active_by_id.get(kid)
            if ak is None or not ak.active:
                continue
            matched_ids.append(ak.key_id)
            dw = alpha * ak.weight
            u = p_inv @ ak.vector
            denom = 1.0 - dw * float(torch.dot(ak.vector, u).item())
            min_denom = denom if min_denom is None else min(min_denom, denom)
            if denom > guard_eps:
                p_inv.addr_(u, u, alpha=(dw / denom))
                downdated_ids.append(ak.key_id)
            else:
                skipped_guard_ids.append(ak.key_id)
        return p_inv, DowndateResult(
            matched_ids=matched_ids,
            downdated_ids=downdated_ids,
            skipped_guard_ids=skipped_guard_ids,
            max_cos=1.0,
            min_denom=min_denom,
        )

    @torch.no_grad()
    def update(
        self,
        k: torch.Tensor,
        weight: float = 0.05,
        key_id: int | None = None,
        meta: str = "",
    ) -> float:
        """Apply exact float64 Sherman-Morrison rank-1 update: (P^{-1} + w k k^T)^{-1}."""
        k64 = k.detach().cpu().to(torch.float64).reshape(-1)
        u = self.p_inv @ k64
        denom = 1.0 + weight * float(torch.dot(k64, u).item())
        if denom > 1e-12:
            self.p_inv.addr_(u, u, alpha=-(weight / denom))
            self._dirty = True
            self.n_updates += 1
            if self.track_keys:
                kid = self._next_key_id if key_id is None else key_id
                self._next_key_id = max(self._next_key_id, kid + 1)
                norm = float(k64.norm().item())
                unit = k64 / max(norm, 1e-12)
                self._active_by_id[kid] = ActiveKey(
                    key_id=kid,
                    vector=k64.clone(),
                    unit_vector=unit,
                    weight=float(weight),
                    active=True,
                    meta=meta,
                )
        return denom

    @torch.no_grad()
    def find_matching_key_ids(
        self,
        k_new: torch.Tensor,
        cos_threshold: float = 0.90,
    ) -> tuple[list[int], float]:
        """Return active `key_id`s whose cosine similarity to `k_new` exceeds `cos_threshold`."""
        active = self.active_keys
        if not active:
            return [], 0.0

        k64 = k_new.detach().cpu().to(torch.float64).reshape(-1)
        k_unit = k64 / max(float(k64.norm().item()), 1e-12)
        bank = torch.stack([ak.unit_vector for ak in active], dim=0)
        cosines = bank @ k_unit
        max_cos = float(cosines.max().item())

        matched = [
            (float(cosines[i].item()), active[i].key_id)
            for i in range(len(active))
            if float(cosines[i].item()) > cos_threshold
        ]
        matched.sort(key=lambda pair: pair[0], reverse=True)
        return [kid for _, kid in matched], max_cos

    @torch.no_grad()
    def downdate_by_ids(
        self,
        key_ids: Sequence[int],
        guard_eps: float = 1e-6,
        max_cos: float = 1.0,
        damping_alpha: float = 1.0,
    ) -> DowndateResult:
        """Apply guarded float64 SM downdates for explicit active `key_id`s (coordinated across layers).

        When `damping_alpha < 1.0`, removes `alpha * w` and retains residual `(1 - alpha) * w` in
        the active key registry so repeated downdates remain algebraically exact.
        """
        matched_ids: list[int] = []
        downdated_ids: list[int] = []
        skipped_guard_ids: list[int] = []
        min_denom: float | None = None
        alpha = float(damping_alpha)

        for kid in key_ids:
            ak = self._active_by_id.get(kid)
            if ak is None or not ak.active:
                continue
            matched_ids.append(ak.key_id)
            dw = alpha * ak.weight
            u = self.p_inv @ ak.vector
            denom = 1.0 - dw * float(torch.dot(ak.vector, u).item())
            min_denom = denom if min_denom is None else min(min_denom, denom)
            if denom > guard_eps:
                self.p_inv.addr_(u, u, alpha=(dw / denom))
                rem = ak.weight - dw
                if rem <= 1e-9 or alpha >= 1.0 - 1e-9:
                    ak.weight = 0.0
                    ak.active = False
                    # Free memory for permanently evicted key vectors
                    self._active_by_id.pop(kid, None)
                else:
                    ak.weight = rem
                self._dirty = True
                self.n_downdates += 1
                downdated_ids.append(ak.key_id)
            else:
                self.n_guard_skips += 1
                skipped_guard_ids.append(ak.key_id)

        return DowndateResult(
            matched_ids=matched_ids,
            downdated_ids=downdated_ids,
            skipped_guard_ids=skipped_guard_ids,
            max_cos=max_cos,
            min_denom=min_denom,
        )

    @torch.no_grad()
    def downdate_matching(
        self,
        k_new: torch.Tensor,
        cos_threshold: float = 0.85,
        guard_eps: float = 1e-6,
        damping_alpha: float = 1.0,
    ) -> DowndateResult:
        """Find active keys with cos(k_new, k_old) > cos_threshold and apply guarded SM downdates."""
        matched_ids, max_cos = self.find_matching_key_ids(k_new, cos_threshold=cos_threshold)
        if not matched_ids:
            return DowndateResult([], [], [], max_cos, None)
        return self.downdate_by_ids(
            matched_ids,
            guard_eps=guard_eps,
            max_cos=max_cos,
            damping_alpha=damping_alpha,
        )


def spectral_profile(residual, spectrum, bands=10):
    """Absolute and fractional energy in ascending eigenvalue bands."""
    values, vectors = spectrum
    energy = (residual.float() @ vectors).square().sum(dim=0)
    total = float(energy.sum())
    absolute = [float(chunk.sum()) for chunk in energy.tensor_split(bands)]
    return {
        "absolute": absolute,
        "fractional": [part / total if total else 0.0 for part in absolute],
        "output_energy": float(energy @ values.clamp_min(0)),
    }
