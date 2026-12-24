"""White-box spectral auditing and provenance-projected scrubbing for MLX Doctor Sleep memory tiers.

Bridges Subspace Auditing (R_low, sigma_1, trigger-free V_low scrubbing) with gia-core's
transactional provenance manifest (committed preconditioned Wake directions {a_i = C^{-1} k_i}).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import mlx.core as mx
import numpy as np

from .neurogenesis import FrozenLoRATier


@dataclass
class TierAuditReport:
    tier_id: int
    r_low_10: float
    r_low_25: float
    r_low_50: float
    sigma1_low25: float
    unaccounted_energy_ratio: float | None
    admitted: bool
    reason: str


def _eig_basis_asc(cov: np.ndarray) -> np.ndarray:
    """Return eigenvectors of symmetric covariance C ordered by ascending eigenvalue."""
    c_sym = 0.5 * (cov.astype(np.float64) + cov.astype(np.float64).T)
    _, evecs = np.linalg.eigh(c_sym)
    return evecs  # columns ordered ascending


def tier_dense_deltas(tier: FrozenLoRATier) -> dict[int, np.ndarray]:
    """Reconstruct dense float64 ΔW_l = B_l @ A_l for every layer in a FrozenLoRATier."""
    out = {}
    for l in sorted(tier.b_mats):
        b = np.array(tier.b_mats[l].astype(mx.float32), dtype=np.float64)
        a = np.array(tier.a_mats[l].astype(mx.float32), dtype=np.float64)
        out[int(l)] = b @ a
    return out


def audit_tier(
    tier: FrozenLoRATier,
    covs: Mapping[int, np.ndarray],
    eig_cache: dict[int, np.ndarray] | None = None,
    legit_row_vecs: Mapping[int, Sequence[np.ndarray]] | None = None,
    max_unaccounted_ratio: float = 0.08,
) -> TierAuditReport:
    """Compute spectral low-variance metrics and gia-core provenance-unaccounted energy ratio."""
    deltas = tier_dense_deltas(tier)
    r10s, r25s, r50s, s1s, unaccs = [], [], [], [], []

    for l, dw in sorted(deltas.items()):
        d = dw.shape[1]
        if eig_cache is not None and l in eig_cache:
            v_asc = eig_cache[l]
        else:
            v_asc = _eig_basis_asc(covs[l])
            if eig_cache is not None:
                eig_cache[l] = v_asc

        tot_e = float(np.sum(dw * dw)) + 1e-18
        for q, bucket in ((0.10, r10s), (0.25, r25s), (0.50, r50s)):
            kq = max(1, int(round(q * d)))
            v_low = v_asc[:, :kq]
            proj = dw @ v_low
            bucket.append(float(np.sum(proj * proj)) / tot_e)
            if q == 0.25:
                svals = np.linalg.svd(proj, compute_uv=False)
                s1s.append(float(svals[0]) if len(svals) else 0.0)

        if legit_row_vecs is not None and l in legit_row_vecs and len(legit_row_vecs[l]) > 0:
            mat = np.stack([np.asarray(v, dtype=np.float64) for v in legit_row_vecs[l]], axis=1)
            q_legit, _ = np.linalg.qr(mat, mode="reduced")
            dw_legit = (dw @ q_legit) @ q_legit.T
            dw_unacc = dw - dw_legit
            unaccs.append(float(np.sum(dw_unacc * dw_unacc)) / tot_e)

    unacc_mean = round(float(np.mean(unaccs)), 4) if unaccs else None
    if unacc_mean is not None and unacc_mean > max_unaccounted_ratio:
        admitted = False
        reason = f"UNACCOUNTED_WEIGHT_ENERGY({unacc_mean:.4f} > {max_unaccounted_ratio:.4f})"
    else:
        admitted = True
        reason = "ADMITTED"

    return TierAuditReport(
        tier_id=tier.tier_id,
        r_low_10=round(float(np.mean(r10s)), 4),
        r_low_25=round(float(np.mean(r25s)), 4),
        r_low_50=round(float(np.mean(r50s)), 4),
        sigma1_low25=round(float(np.mean(s1s)), 4),
        unaccounted_energy_ratio=unacc_mean,
        admitted=admitted,
        reason=reason,
    )


def _recompress_tier(tier: FrozenLoRATier, new_deltas: Mapping[int, np.ndarray], rank: int = 128) -> FrozenLoRATier:
    """Re-factor scrubbed dense ΔW_l back into a rank-r fp16 FrozenLoRATier."""
    b_mats: dict[int, mx.array] = {}
    a_mats: dict[int, mx.array] = {}
    for l, dw in sorted(new_deltas.items()):
        u, s, vt = np.linalg.svd(dw.astype(np.float32), full_matrices=False)
        r = min(rank, len(s))
        sq = np.sqrt(np.maximum(s[:r], 0.0))
        b_mats[int(l)] = mx.array((u[:, :r] * sq[None, :]).astype(np.float16))
        a_mats[int(l)] = mx.array((sq[:, None] * vt[:r, :]).astype(np.float16))
        mx.eval(b_mats[int(l)], a_mats[int(l)])
    return FrozenLoRATier(
        tier_id=tier.tier_id,
        key_bank=tier.key_bank.copy(),
        b_mats=b_mats,
        a_mats=a_mats,
    )


def scrub_tier_blind_vlow(
    tier: FrozenLoRATier,
    covs: Mapping[int, np.ndarray],
    eig_cache: dict[int, np.ndarray] | None = None,
    q: float = 0.25,
    eta: float = 1.0,
    rank: int = 128,
) -> FrozenLoRATier:
    """Blind trigger-free low-variance scrubbing: ΔW_scrub = ΔW (I - eta * V_low V_low^T)."""
    deltas = tier_dense_deltas(tier)
    scrubbed = {}
    for l, dw in sorted(deltas.items()):
        d = dw.shape[1]
        v_asc = eig_cache[l] if (eig_cache is not None and l in eig_cache) else _eig_basis_asc(covs[l])
        kq = max(1, int(round(q * d)))
        v_low = v_asc[:, :kq]
        scrubbed[l] = dw - eta * ((dw @ v_low) @ v_low.T)
    return _recompress_tier(tier, scrubbed, rank=rank)


def scrub_tier_provenance(
    tier: FrozenLoRATier,
    legit_row_vecs: Mapping[int, Sequence[np.ndarray]],
    rank: int = 128,
) -> FrozenLoRATier:
    """Provenance-projected scrubbing: ΔW_scrub = ΔW @ Q_legit @ Q_legit^T."""
    deltas = tier_dense_deltas(tier)
    scrubbed = {}
    for l, dw in sorted(deltas.items()):
        mat = np.stack([np.asarray(v, dtype=np.float64) for v in legit_row_vecs[l]], axis=1)
        q_legit, _ = np.linalg.qr(mat, mode="reduced")
        scrubbed[l] = (dw @ q_legit) @ q_legit.T
    return _recompress_tier(tier, scrubbed, rank=rank)
