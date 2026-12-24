"""Faithful deterministic gia-core authority kernel bridging L1/L2 truth to MLXRuntimeClient.

Implements the strict epistemic contract from notes/cognitive-core-gia-architecture.md:
  - TransactionalStore: monotonic revision numbers + SHA-256 provenance digests + audit log.
  - CapabilityAuthority.project(): projects only epistemically admissible capabilities.
  - CapabilityAuthority.execute(): atomic revision revalidation + deterministic epistemic gate.
  - Coordinated memory lifecycle: commits/revocations drive /memory/{wake,evict,sleep} on the
    MLX runtime while keeping parametric memory strictly non-authoritative.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .client import MLXRuntimeClient
from .eval_mlx import policy


def _digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class ProvenanceEntry:
    revision: int
    action: str
    verdict: str | None
    record_ids: list[str]
    capability_digest: str
    entry_digest: str
    payload: dict[str, Any] = field(default_factory=dict)


class TransactionalStore:
    """Authoritative L2 store with monotonic revisions and tamper-evident provenance log."""

    def __init__(self):
        self.revision: int = 0
        self.records: dict[str, dict[str, Any]] = {}
        self.audit_log: list[ProvenanceEntry] = []

    def commit(
        self,
        *,
        expected_revision: int,
        action: str,
        key: str,
        value: dict[str, Any],
        verdict: str | None,
        record_ids: list[str],
        capability_set: list[str],
    ) -> ProvenanceEntry:
        if expected_revision != self.revision:
            raise ValueError(f"REVISION_CONFLICT: expected {expected_revision}, actual {self.revision}")
        self.revision += 1
        self.records[key] = dict(value)
        cap_digest = _digest(capability_set)
        entry_digest = _digest(
            {
                "rev": self.revision,
                "action": action,
                "key": key,
                "value": value,
                "verdict": verdict,
                "record_ids": record_ids,
                "cap": cap_digest,
            }
        )
        entry = ProvenanceEntry(
            revision=self.revision,
            action=action,
            verdict=verdict,
            record_ids=list(record_ids),
            capability_digest=cap_digest,
            entry_digest=entry_digest,
            payload=dict(value),
        )
        self.audit_log.append(entry)
        return entry


class CapabilityAuthority:
    """Deterministic epistemic gate & capability projector (zero neural authority)."""

    def __init__(self, store: TransactionalStore):
        self.store = store

    def project(self, extracted_fields: list[bool] | None) -> list[str]:
        """Project only epistemically admissible capabilities given current extracted predicates."""
        if extracted_fields is None:
            return ["run_partial_check", "run_exhaustive_check"]
        verdict = policy(*extracted_fields)
        if verdict == "undetermined":
            # Partial confirmation without counterexample: WITHHOLD certify_preserved!
            return ["run_exhaustive_check", "record_undetermined"]
        if verdict == "preserved":
            return ["certify_preserved"]
        if verdict == "refuted":
            return ["certify_refuted"]
        if verdict == "inconsistent":
            return ["certify_inconsistent"]
        return ["record_undetermined"]

    def execute(
        self,
        *,
        expected_revision: int,
        target_key: str,
        extracted_fields: list[bool],
        record_ids: list[str],
        requested_capability: str,
    ) -> tuple[str, ProvenanceEntry]:
        allowed = self.project(extracted_fields)
        if requested_capability not in allowed:
            raise PermissionError(f"CAPABILITY_DENIED: {requested_capability} not in {allowed}")
        verdict = policy(*extracted_fields)
        assert verdict is not None, "Impossible predicate combination"
        entry = self.store.commit(
            expected_revision=expected_revision,
            action=requested_capability,
            key=target_key,
            value={"fields": extracted_fields, "verdict": verdict},
            verdict=verdict,
            record_ids=record_ids,
            capability_set=allowed,
        )
        return verdict, entry


class GIAAgentLoop:
    """Live multi-turn agent loop: Planner -> L1 Probe -> Pure Extractor -> Authority -> Synthesizer."""

    def __init__(self, client: MLXRuntimeClient, store: TransactionalStore, authority: CapabilityAuthority):
        self.client = client
        self.store = store
        self.authority = authority
        self._active_memory_ids: dict[str, int] = {}
        self._next_mem_id: int = 5000

    def run_verification_task(
        self,
        task_key: str,
        query: str,
        l1_probes: dict[str, Callable[[], tuple[str, str]]],
    ) -> dict[str, Any]:
        """Run multi-turn epistemic verification starting from partial evidence to certified verdict."""
        turns = []
        # Turn 1: L1 partial probe -> pure-core /extract -> authority withholds certify_preserved
        rec_id_1, report_1 = l1_probes["partial"]()
        ext_1 = self.client.extract(report_1)
        assert ext_1["pure_core_enforced"] is True and ext_1["fields"] is not None
        caps_1 = self.authority.project(ext_1["fields"])
        assert "certify_preserved" not in caps_1, "Authority must withhold certify_preserved on partial evidence"

        verdict_1, entry_1 = self.authority.execute(
            expected_revision=self.store.revision,
            target_key=task_key,
            extracted_fields=ext_1["fields"],
            record_ids=[rec_id_1],
            requested_capability="record_undetermined",
        )
        plan_1 = self.client.plan(query, caps_1)
        turns.append(
            {
                "turn": 1,
                "record_id": rec_id_1,
                "extracted_fields": ext_1["fields"],
                "projected_caps": caps_1,
                "committed_verdict": verdict_1,
                "revision": entry_1.revision,
                "planner_choice": plan_1["capability"],
            }
        )

        # Turn 2: L1 exhaustive probe -> pure-core /extract -> authority certifies terminal verdict
        rec_id_2, report_2 = l1_probes["exhaustive"]()
        ext_2 = self.client.extract(report_2)
        assert ext_2["pure_core_enforced"] is True and ext_2["fields"] is not None
        caps_2 = self.authority.project(ext_2["fields"])
        verdict_2, entry_2 = self.authority.execute(
            expected_revision=entry_1.revision,
            target_key=task_key,
            extracted_fields=ext_2["fields"],
            record_ids=[rec_id_1, rec_id_2],
            requested_capability=caps_2[0],
        )
        synth = self.client.synthesize(
            verdict=verdict_2,
            provenance={
                "task_key": task_key,
                "revision": entry_2.revision,
                "digest": entry_2.entry_digest,
                "record_ids": entry_2.record_ids,
            },
        )
        turns.append(
            {
                "turn": 2,
                "record_id": rec_id_2,
                "extracted_fields": ext_2["fields"],
                "projected_caps": caps_2,
                "committed_verdict": verdict_2,
                "revision": entry_2.revision,
                "digest": entry_2.entry_digest,
                "synthesis": synth["summary"],
            }
        )
        return {"task_key": task_key, "final_verdict": verdict_2, "final_revision": entry_2.revision, "turns": turns}

    def commit_fact(self, fact_key: str, prompt: str, subject: str, target: str) -> dict[str, Any]:
        """Authoritatively commit fact in L2 store, then mirror hint into MLX Doctor Sleep via /memory/wake."""
        mem_id = self._next_mem_id
        self._next_mem_id += 1
        entry = self.store.commit(
            expected_revision=self.store.revision,
            action="commit_fact",
            key=fact_key,
            value={"prompt": prompt, "subject": subject, "target": target},
            verdict="committed",
            record_ids=[f"fact:{fact_key}:v1"],
            capability_set=["commit_fact"],
        )
        wake = self.client.memory_wake(prompt, subject, target, edit_id=mem_id, steps=6, lr=1.5e-3, max_norm=0.25)
        self._active_memory_ids[fact_key] = mem_id
        return {"revision": entry.revision, "mem_id": mem_id, "wake": wake}

    def revoke_and_update_fact(self, fact_key: str, prompt: str, subject: str, new_target: str) -> dict[str, Any]:
        """Authoritatively revoke old fact -> commit new fact in L2, then /memory/evict + /memory/wake."""
        old_id = self._active_memory_ids.pop(fact_key, None)
        evict = self.client.memory_evict([old_id], alpha=0.75) if old_id is not None else None
        new_id = self._next_mem_id
        self._next_mem_id += 1
        entry = self.store.commit(
            expected_revision=self.store.revision,
            action="revoke_and_update",
            key=fact_key,
            value={"prompt": prompt, "subject": subject, "target": new_target},
            verdict="updated",
            record_ids=[f"fact:{fact_key}:v2"],
            capability_set=["revoke_and_update"],
        )
        wake = self.client.memory_wake(prompt, subject, new_target, edit_id=new_id, steps=6, lr=1.5e-3, max_norm=0.25)
        self._active_memory_ids[fact_key] = new_id
        return {"revision": entry.revision, "evict": evict, "new_mem_id": new_id, "wake": wake}
