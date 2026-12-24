"""Phase 3 · UnifiedMLXRuntime combining Frozen 4-bit Cognitive Core + MLX Doctor Sleep + gia-core contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import mlx_lm
from mlx_lm.sample_utils import make_sampler
import numpy as np

from .adapters import (
    ParallelMemoryBlock,
    TierRouter,
    install_memory_blocks,
    run_sleep_sft,
    set_memory_mode,
    train_wake_step,
)
from .covariance import Float64CovarianceState, SpectralGauge, compute_or_load_key_covariance
from .eval_mlx import GA4_SCHEMA_PROMPT, format_chat, parse_ga4_json, policy
from .neurogenesis import batched_lru_evict, freeze_active_to_tier, load_tiers, save_tiers
from .trace_store import LRUQueue, Rank1TraceStore


class UnifiedMLXRuntime:
    """Single-process Apple Silicon MLX runtime with strict epistemic separation for gia-core.

    - Authoritative truth lives in gia-core (never parametric memory).
    - `/extract` always runs with `active_enabled=False, tiers_enabled=False` (pure Cognitive Core).
    - `/plan` and `/synthesize` may use associative Doctor Sleep memory when enabled, but never
      certify verdicts or override gia-core revisions.
    - `/memory/wake`, `/memory/sleep`, `/memory/evict`, `/memory/freeze` expose explicit lifecycle hooks.
    """

    def __init__(
        self,
        model_path: str | Path,
        cov_cache_dir: str | Path,
        layers: Sequence[int] = (12, 13, 14, 15, 16),
        d_model: int = 2048,
        tier_threshold: float = 0.90,
        lru_capacity: int = 1000,
        tiers_dir: str | Path | None = None,
        cov_texts: Sequence[str] = (),
    ):
        self.model_path = str(model_path)
        self.layers = list(layers)
        self.model, self.tok = mlx_lm.load(self.model_path)
        self.blocks, self.router = install_memory_blocks(
            self.model, layers=self.layers, d_model=d_model, tier_threshold=tier_threshold
        )
        covs = compute_or_load_key_covariance(
            self.model, self.tok, self.blocks, cov_texts, Path(cov_cache_dir), n_tokens=6000, seq_len=256
        )
        mean_path = Path(cov_cache_dir) / f"mean_layer_{self.layers[0]}.npy"
        if mean_path.exists():
            self.router.key_mean = np.load(mean_path)
        self.cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in self.layers}
        self.gauges = {l: SpectralGauge(covs[l]) for l in self.layers}
        self.trace_store = Rank1TraceStore()
        self.lru = LRUQueue(capacity=lru_capacity)
        self.wake_keys: dict[int, list[np.ndarray]] = {l: [] for l in self.layers}
        self.entry_keys: list[np.ndarray] = []
        self._next_edit_id = 1
        self._sampler = make_sampler(temp=0.0)

        if tiers_dir is not None and (Path(tiers_dir) / "tiers.safetensors").exists():
            load_tiers(Path(tiers_dir), self.router)

    def _generate(self, user_prompt: str, max_tokens: int = 128, *, active: bool, tiers: bool) -> str:
        set_memory_mode(self.router, active_enabled=active, tiers_enabled=tiers)
        chat = format_chat(self.tok, user_prompt)
        return mlx_lm.generate(
            self.model, self.tok, prompt=chat, max_tokens=max_tokens, sampler=self._sampler, verbose=False
        ).strip()

    # --- Cognitive Core Roles (gia-core contract) ---

    def plan(self, query: str, capability_set: Sequence[str], use_memory: bool = True, max_tokens: int = 128) -> dict[str, Any]:
        caps = "\n".join(f"- {c}" for c in capability_set)
        prompt = (
            f"You are a constrained planner. Choose ONE action strictly from the allowed capabilities below.\n"
            f"Allowed capabilities:\n{caps}\n\n"
            f"Task: {query}\n\n"
            f'Return ONLY valid JSON: {{"capability": "<one allowed capability>", "reason": "<brief reason>"}}'
        )
        raw = self._generate(prompt, max_tokens=max_tokens, active=use_memory, tiers=use_memory)
        chosen = None
        try:
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end != -1:
                obj = json.loads(raw[start : end + 1])
                cand = obj.get("capability")
                if cand in capability_set:
                    chosen = cand
        except ValueError:
            pass
        return {"capability": chosen, "allowed": list(capability_set), "raw": raw}

    def extract(self, record: str, schema_prompt: str = GA4_SCHEMA_PROMPT, max_tokens: int = 64) -> dict[str, Any]:
        """Strict pure-core extraction: active_enabled=False, tiers_enabled=False (zero parametric leakage)."""
        raw = self._generate(schema_prompt.format(record=record), max_tokens=max_tokens, active=False, tiers=False)
        fields, err = parse_ga4_json(raw)
        verdict = policy(*fields) if (err is None and fields is not None) else None
        return {
            "fields": fields,
            "error": err,
            "deterministic_policy_verdict": verdict,
            "pure_core_enforced": True,
            "raw": raw,
        }

    def synthesize(self, verdict: str, provenance: dict[str, Any], use_memory: bool = False, max_tokens: int = 128) -> dict[str, Any]:
        """Render a certified gia-core terminal verdict + provenance without altering the verdict."""
        prompt = (
            f"Summarize the certified verification decision below in 1-2 concise sentences. "
            f"Do NOT change or upgrade the verdict.\n"
            f"Certified verdict: {verdict}\n"
            f"Provenance: {json.dumps(provenance)}\n"
        )
        text = self._generate(prompt, max_tokens=max_tokens, active=use_memory, tiers=use_memory)
        return {"verdict": verdict, "provenance": provenance, "summary": text}

    # --- Doctor Sleep Memory Lifecycle Hooks ---

    def memory_wake(
        self,
        prompt: str,
        subject: str,
        target: str,
        edit_id: int | None = None,
        steps: int = 6,
        lr: float = 1.5e-3,
        max_norm: float = 0.15,
    ) -> dict[str, Any]:
        set_memory_mode(self.router, active_enabled=True, tiers_enabled=False)
        eid = edit_id if edit_id is not None else self._next_edit_id
        self._next_edit_id = max(self._next_edit_id, eid + 1)
        wres = train_wake_step(
            self.model,
            self.tok,
            self.blocks,
            prompt=prompt,
            subject=subject,
            target_str=target,
            cov_states=self.cov_states,
            gauges=self.gauges,
            edit_id=eid,
            steps=steps,
            lr=lr,
            max_norm=max_norm,
            trace_store=self.trace_store,
        )
        for l in self.layers:
            self.wake_keys[l].append(wres.layer_keys[l])
        self.entry_keys.append(wres.entry_key)
        evicted = self.lru.touch(eid)
        evict_stats = None
        if evicted:
            st = batched_lru_evict(self.blocks, self.cov_states, self.trace_store, evicted)
            evict_stats = {"evicted_ids": evicted, "downdated": st.n_downdated, "guard_skips": st.n_guard_skips}
        return {
            "edit_id": eid,
            "loss_before": round(wres.loss_before, 4),
            "loss_after": round(wres.loss_after, 4),
            "r_c_mean": round(wres.r_c_mean, 4),
            "auto_evicted": evict_stats,
        }

    def memory_evict(self, edit_ids: Sequence[int], alpha: float = 1.0) -> dict[str, Any]:
        for eid in edit_ids:
            self.lru.remove(eid)
        st = batched_lru_evict(self.blocks, self.cov_states, self.trace_store, edit_ids, alpha=alpha)
        return {
            "requested": st.n_requested,
            "downdated": st.n_downdated,
            "guard_skips": st.n_guard_skips,
            "traces_subtracted": st.n_traces_subtracted,
        }

    def memory_sleep(self, chunks: Sequence[list[int]], steps: int = 20, lr: float = 1e-4) -> dict[str, Any]:
        last_loss = run_sleep_sft(
            self.model,
            self.blocks,
            chunks,
            steps=steps,
            rank=8,
            lr=lr,
            router=self.router,
            use_kl_distill=True,
            protect_keys=self.wake_keys,
        )
        return {"steps": steps, "last_kl_loss": round(last_loss, 4)}

    def memory_freeze_tier(self, rank: int = 128, save_dir: str | Path | None = None) -> dict[str, Any]:
        tier = freeze_active_to_tier(self.blocks, self.cov_states, self.router, self.entry_keys, rank=rank)
        self.entry_keys = []
        self.wake_keys = {l: [] for l in self.layers}
        saved_bytes = save_tiers(self.router.tiers, Path(save_dir)) if save_dir is not None else 0
        return {
            "tier_id": tier.tier_id,
            "n_keys": int(tier.key_bank.shape[0]),
            "total_tiers": len(self.router.tiers),
            "saved_bytes": saved_bytes,
        }
