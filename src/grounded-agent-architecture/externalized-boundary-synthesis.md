# Externalized Boundary Synthesis · Grounded Agent Architecture

Across four independent threads in this repository—**Agrippa**, **Kant A3**, **Plato’s
Weight Space**, and **Grounded Agent Architecture (`GA1`–`GA4`)**—experiments aimed at
the *Cognitive Core* question (*which properties are intrinsic to the reasoning substrate
vs. externalized?*) converge on the same architectural boundary.

## Converging evidence

| Thread | Intervention tested | Intrinsic / single-pass outcome | Externalized-boundary outcome |
|---|---|---|---|
| **GA1–GA2** ([`01`](experiments/01-verification-kernel.md), [`02`](experiments/02-grounded-agent-eval.md)) | State, admissibility & provenance over 15,000 steps | `self_check`: `4,166` budget violations, `219` refusal overrides, `11,537` drifted steps, `1.6%` exact replay | `full_kernel`: **`0` violations, `0` overrides, `0` drift, `100.0%` exact replay** (proved inductively in Lean) |
| **GA3** ([`03`](experiments/03-scaffolding-ladder.md)) | Substrate scale (`4B → 9B → 14B`) vs. 5 scaffolding rungs | Scale alone moved raw `ledger` provenance `4/12 → 7/12` while increasing unsupported claims (`2 → 5`) | `claim_verifier` → `12/12` provenance; `external_probe` → `12/12` truth (orthogonal step transitions) |
| **Plato’s Weight Space** ([synthesis](../platos-weight-space/cognitive-core-synthesis.md)) | 1D steering, activation patching, rank-2 MLP LoRA (4 Lean 4-shuffle ablations) | 1D vectors act as blunt dials; **every** rank-2 LoRA variant scored **`0/30`** on matched Lean coverage pairs across 4 unseen shuffles | Exact weight/logit restoration confirmed, but Criterion 4 failed the strict 4-shuffle gate |
| **Kant A3 (`08`–`13`)** ([summary](../kant-transcendental/research-summary.md)) | Formula removal, scope cues, explicit 4-way rules, scoped options, greedy CoT, JSON handoff | Report-only partial confirmation stayed **`0/20`** stable (`1tok`) and **`0/10`** (`gen`), even when scoped options fixed the gold triple (`4/4`) | **Structured JSON extraction → deterministic policy (`13`):** **`20/20` confirming pairs** (`10/10` `log`, `10/10` `narrative`), `26/26` on `log`, `0` false `preserved` |
| **GA4 (`04`)** ([code transfer](experiments/04-code-coverage-transfer.md)) | Out-of-domain transfer to 64 software-verification reports (`ci_log` + `pr_narrative`) | `1tok orig`: **`0/16`** `partial_pass`; `1tok scoped`: **`0/8`** stable on `pr_narrative` `partial_fail`; base models unstable across all 3 families | **Structured JSON extraction → deterministic policy:** **`64/64` (100%, `0` parse errors)** across all 8 functions, 4 regimes, and both formats |

## The resulting Grounded Agent Architecture pattern

Keep the neural substrate on the task it handles reliably—**structured fact extraction**
from logs or prose into a typed schema—and move three responsibilities permanently outside
the model weights into a deterministic verification kernel:

1. **Authoritative state & admissibility gating (`GA1`–`GA2`):** State transitions and
   refusal/budget constraints are checked and applied by the kernel, never trusted to
   fluent self-checks.
2. **Provenance & independent measurement channels (`GA3`, Agrippa):** Corroboration
   tracking (shared vs. independent derivation records) and external measurement probes
   are separate, explicit channels.
3. **Epistemic verdict policy (`Kant A3 11–13`, `GA4`):** Universal-vs-partial stopping
   and abstention decisions (`preserved` / `refuted` / `inconsistent` / `undetermined`)
   are computed deterministically from extracted evidence fields rather than elicited from
   single-pass logits, prompt rules, or low-rank weight edits.

## Scope

This synthesis is an architectural conclusion grounded in the tested benchmarks and model
scales (`2B`–`24B`). It establishes that factoring extraction from deterministic policy
dominates every tested prompt-level and rank-2 weight-editing baseline on both symbolic
Boolean worlds and bounded code-verification reports; it does not claim impossibility for
larger-scale fine-tuning or general-purpose theorem proving.
