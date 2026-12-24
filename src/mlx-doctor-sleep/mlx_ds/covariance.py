"""CPU float64 key covariance, guarded Sherman-Morrison P_inv updates/downdates, and R_C gauge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import numpy as np


@dataclass
class DowndateResult:
    applied: bool
    denom: float
    reason: str = ""


class Float64CovarianceState:
    """Online float64 inverse covariance P_inv = (beta * C_0 + I + sum k_i k_i^T)^{-1} on CPU NumPy.

    At d = 2048, P_inv is 33.5 MB (85x smaller than dense d_ff = 18944) and updates in < 1 ms.
    """

    def __init__(self, cov_c0: np.ndarray, ridge_lambda: float = 0.05):
        c0 = np.asarray(cov_c0, dtype=np.float64)
        c0 = 0.5 * (c0 + c0.T)
        self.d = c0.shape[0]
        self.ridge_lambda = float(ridge_lambda)
        mean_diag = float(np.diag(c0).mean())
        self.reg = self.ridge_lambda * max(mean_diag, 1e-6)
        mat = c0 + self.reg * np.eye(self.d, dtype=np.float64)
        self.p_inv_0 = np.linalg.inv(mat)
        self.p_inv_0 = 0.5 * (self.p_inv_0 + self.p_inv_0.T)
        self.p_inv = self.p_inv_0.copy()
        self._keys: dict[int, tuple[np.ndarray, float]] = {}

    def reset(self) -> None:
        self.p_inv = self.p_inv_0.copy()
        self._keys.clear()

    def project(self, k: np.ndarray) -> np.ndarray:
        """Return P_inv @ k as float32."""
        kf = np.asarray(k, dtype=np.float64)
        return (self.p_inv @ kf).astype(np.float32)

    def update(self, k: np.ndarray, weight: float = 1.0, key_id: int | None = None) -> None:
        """Rank-1 Sherman-Morrison update: (P + w k k^T)^{-1}."""
        kf = np.asarray(k, dtype=np.float64)
        pk = self.p_inv @ kf
        denom = 1.0 + weight * float(np.dot(kf, pk))
        if denom <= 1e-12:
            return
        self.p_inv -= (weight / denom) * np.outer(pk, pk)
        if key_id is not None:
            self._keys[key_id] = (kf.astype(np.float32), float(weight))

    def downdate(self, key_id: int, alpha: float = 1.0, min_denom: float = 0.05) -> DowndateResult:
        """Guarded rank-1 Sherman-Morrison downdate for LRU eviction / revocation."""
        entry = self._keys.pop(key_id, None)
        if entry is None:
            return DowndateResult(applied=False, denom=1.0, reason="missing_key")
        k32, w = entry
        kf = k32.astype(np.float64)
        eff_w = alpha * w
        pk = self.p_inv @ kf
        denom = 1.0 - eff_w * float(np.dot(kf, pk))
        if denom < min_denom:
            return DowndateResult(applied=False, denom=denom, reason="guard_skip")
        self.p_inv += (eff_w / denom) * np.outer(pk, pk)
        return DowndateResult(applied=True, denom=denom)


class SpectralGauge:
    """Measures incoming edit alignment with clean-text covariance: R_C(k) = (k^T C_0 k) / (k^T k)."""

    def __init__(self, cov_c0: np.ndarray):
        self.c0 = np.asarray(cov_c0, dtype=np.float64)

    def score(self, k: np.ndarray) -> float:
        kf = np.asarray(k, dtype=np.float64)
        denom = float(np.dot(kf, kf)) + 1e-12
        return float(kf @ (self.c0 @ kf)) / denom


def compute_or_load_key_mean(
    model,
    tokenizer,
    entry_block,
    texts: Sequence[str],
    cache_path: Path,
    n_tokens: int = 4000,
    seq_len: int = 256,
) -> np.ndarray:
    """Compute or load mean residual-stream vector mu = E[x] at entry layer (excluding pos 0)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return np.load(cache_path)
    acc = np.zeros((entry_block.d_model,), dtype=np.float64)
    total = 0
    entry_block.capture_inputs = True
    try:
        for text in texts:
            if total >= n_tokens:
                break
            ids = tokenizer.encode(text)
            if len(ids) < 8:
                continue
            ids = ids[:seq_len]
            _ = model(mx.array([ids]))
            mx.eval(entry_block.last_input)
            x = np.array(entry_block.last_input.astype(mx.float32))[0, 1:].astype(np.float64)
            acc += x.sum(axis=0)
            total += x.shape[0]
    finally:
        entry_block.capture_inputs = False
        entry_block.last_input = None
    mu = (acc / max(total, 1)).astype(np.float32)
    np.save(cache_path, mu)
    return mu


def compute_or_load_key_covariance(
    model,
    tokenizer,
    blocks: dict[int, object],
    texts: Sequence[str],
    cache_dir: Path,
    n_tokens: int = 4000,
    seq_len: int = 256,
) -> dict[int, np.ndarray]:
    """Compute or load uncentered residual-stream covariance C_0 = E[x x^T] entering `blocks`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    covs: dict[int, np.ndarray] = {}
    missing = []
    for l in sorted(blocks):
        p = cache_dir / f"cov_layer_{l}.npy"
        if p.exists():
            covs[l] = np.load(p)
        else:
            missing.append(l)
    if not missing:
        return covs

    d = blocks[missing[0]].d_model
    acc = {l: np.zeros((d, d), dtype=np.float64) for l in missing}
    total_toks = 0

    for l in missing:
        blocks[l].capture_inputs = True

    try:
        for text in texts:
            if total_toks >= n_tokens:
                break
            ids = tokenizer.encode(text)
            if len(ids) < 8:
                continue
            ids = ids[:seq_len]
            _ = model(mx.array([ids]))
            mx.eval(*[blocks[l].last_input for l in missing])
            for l in missing:
                x = np.array(blocks[l].last_input.astype(mx.float32))[0].astype(np.float64)
                acc[l] += x.T @ x
            total_toks += len(ids)
    finally:
        for l in missing:
            blocks[l].capture_inputs = False
            blocks[l].last_input = None

    for l in missing:
        covs[l] = acc[l] / max(total_toks, 1)
        np.save(cache_dir / f"cov_layer_{l}.npy", covs[l])
    return covs
