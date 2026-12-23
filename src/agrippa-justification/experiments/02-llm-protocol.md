# A2 · Recursive AI verification

**Status: Documented experiment series complete.** The [pilot](02-ollama-pilot.md) tested explicit source dependence, the [bounded search](03-evidence-search.md) let the model request records, the [fixed evidence comparison](04-fixed-evidence.md) tested recap format, the [record order follow-up](05-record-order-results.md) varied report order and distractor position, and the [certificate comparison](06-certificate-format.md) tested how independence was expressed. The [tracing comparison](07-certificate-tracing.md) asked both models to name the readings and check whether a certificate covered that pair.

The [deterministic replay](08-certificate-replay.md) checked judgments against complete records. The [verified search](09-verified-search.md) tests the check on records acquired by the model under a budget.

The [menu constraint](10-query-constraints.md) and [stopping requirement](11-stopping-policy.md) distinguish valid requests from sufficient evidence. The [final recursive comparison](12-recursive-grounding.md) holds acquisition fixed to compare derivability, dependence, and factual acceptance on the same records.

## Question and hypothesis

Can an LLM agent distinguish additional reasoning from additional evidence? The proposed hypothesis is that tracking source dependencies reduces false claims of independent corroboration.

## Design

Generate small claim graphs with known root facts and inference rules. Have an agent evaluate a claim and request supporting reasons. Compare a plain recursive verifier with a verifier given source identifiers and a dependency ledger.

Include shared sources repeated through several agents, cycles with and without an external root, a long chain, and genuinely new observations. Include false root claims and correlated sources with distinct identifiers. The latter test the limits of provenance alone.

Use the Lean derivation model to check derivability in the finite cases. Assign factual truth and source reliability independently in the simulator. Record which claims depend on which sources.

## Measures and controls

Measure false acceptance, detection of shared sources, appropriate abstention, verification cost, and accuracy after new evidence arrives. Match the evidence and request budgets across conditions. Include a direct source-checking baseline and an oracle with the full dependency graph.

Freeze task generation, scoring, prompts, model versions, seeds, and budgets before evaluating held-out cases. Report failures and timeouts separately. Distinguish formal derivability from factual truth.

## Limits and stop rule

Known source identities are an assumption in the first experiment. Separate identifiers can hide dependence. A later study could test inferred provenance, with an independent evaluation of its accuracy.

Before running, review prior work on evidence provenance and multi-agent verification. Stop or revise if an equivalent evaluation already exists or the task makes the correct answer trivial from the labels.
