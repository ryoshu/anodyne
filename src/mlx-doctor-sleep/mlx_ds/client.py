"""Zero-dependency HTTP client for UnifiedMLXRuntime (used by gia-core / agent loops)."""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Sequence


class MLXRuntimeClient:
    """Thin JSON-over-HTTP client matching the gia-core <-> MLX Cognitive Core contract."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def _get(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def plan(self, query: str, capability_set: Sequence[str], use_memory: bool = True) -> dict[str, Any]:
        return self._post("/plan", {"query": query, "capability_set": list(capability_set), "use_memory": use_memory})

    def extract(self, record: str) -> dict[str, Any]:
        return self._post("/extract", {"record": record})

    def synthesize(self, verdict: str, provenance: dict[str, Any]) -> dict[str, Any]:
        return self._post("/synthesize", {"verdict": verdict, "provenance": provenance})

    def memory_wake(
        self,
        prompt: str,
        subject: str,
        target: str,
        edit_id: int | None = None,
        steps: int = 6,
        lr: float = 1.5e-3,
        max_norm: float = 0.25,
    ) -> dict[str, Any]:
        return self._post(
            "/memory/wake",
            {
                "prompt": prompt,
                "subject": subject,
                "target": target,
                "edit_id": edit_id,
                "steps": steps,
                "lr": lr,
                "max_norm": max_norm,
            },
        )

    def memory_evict(self, edit_ids: Sequence[int], alpha: float = 0.75) -> dict[str, Any]:
        return self._post("/memory/evict", {"edit_ids": list(edit_ids), "alpha": alpha})

    def memory_sleep(self, texts: Sequence[str], steps: int = 10, lr: float = 1e-4) -> dict[str, Any]:
        return self._post("/memory/sleep", {"texts": list(texts), "steps": steps, "lr": lr})

    def memory_freeze(self, rank: int = 128, save_dir: str | None = None) -> dict[str, Any]:
        return self._post("/memory/freeze", {"rank": rank, "save_dir": save_dir})

    def memory_recall(self, facts: Sequence[tuple[str, str]], active: bool = True, tiers: bool = True) -> dict[str, Any]:
        return self._post(
            "/memory/recall",
            {"facts": [{"prompt": p, "target": t} for p, t in facts], "active": active, "tiers": tiers},
        )
