# Agrippa · Justification and evidence

Can repeated reasoning create new grounds for a claim? This study separates formal derivability, the provenance of evidence, and epistemic justification.

1. [Literature review](literature-review.md) covers the regress argument and related formal work.
2. [A1 · Derivation and shared premises](experiments/01-derivation-results.md) records the Lean model and proof.
3. [A2 · Recursive AI verification](experiments/02-llm-protocol.md) includes a [local Ollama pilot](experiments/02-ollama-pilot.md), [bounded evidence search](experiments/03-evidence-search.md), and a [fixed evidence comparison](experiments/04-fixed-evidence.md).
4. The [record order follow-up](experiments/05-record-order-results.md) varies report order and distractor position independently.
5. The [certificate format comparison](experiments/06-certificate-format.md) measures correct recognition of independence and false claims on wrong-pair controls.
6. The [certificate tracing comparison](experiments/07-certificate-tracing.md) measures whether explicitly identifying both readings before judging improves accuracy.
7. The [deterministic replay](experiments/08-certificate-replay.md) compares checking the proposed pair with verifying each report’s source trace.
8. The [verified evidence search](experiments/09-verified-search.md) compares model verdicts with deterministic checks on records gathered under a request budget.
9. The [query constraint comparison](experiments/10-query-constraints.md) tests whether enforcing the same action menu in decoding changes evidence acquisition.
10. The [stopping-policy comparison](experiments/11-stopping-policy.md) tests whether requiring complete report paths changes acquisition and verdicts.
11. The [recursive grounding experiment](experiments/12-recursive-grounding.md) compares Lean derivability, policy decisions, and simulator truth across cycles, bounded chains, and dependent reports.

The documented experiment series is complete. See the [research summary](research-summary.md) for the findings and their implications for Anodyne.

## Lean reproduction

Run from the repository root.

```sh
lake env lean src/agrippa-justification/experiments/A1Derivation.lean
```
