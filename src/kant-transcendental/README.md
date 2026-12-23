# Kant · Coherence and synthesis

Can locally consistent representations support a globally coherent account of experience?

[Research map](../structural_foundations_research_map.md) · [Experiments](experiments/)

## KTA1 · First antinomy

Can finite observations establish whether a past has a beginning? The [results](experiments/01-finite-evidence-results.md) prove an impossibility for unrestricted histories and a decision rule under a known length bound.

## Remaining experiments

| Study | Question | Control |
|---|---|---|
| KTA2 · Composition | Does a divisible whole require atomic parts? | Compare finite ranked parts with indefinitely refinable cylinders. |
| KTA3 · Causality and freedom | Can deterministic mechanisms exhibit control by reasons? | Compare observationally identical mechanisms under intervention. |
| KTA4 · Necessity | Does necessary existence of something imply a necessary individual? | Construct varying existence across worlds and state the extra condition needed for a common witness. |

All three studies are complete.

- [KTA2 results](experiments/02-composition-results.md)
- [KTA3 results](experiments/03-causality-results.md)
- [KTA4 results](experiments/04-necessity-results.md)

Each study records its model, prior work, proof, and philosophical scope. These are narrow models of the antinomies. The literature covers the underlying mathematics, so the results serve as formal baselines.

## Literature assessment

The searches covered Kant’s antinomies, atomless algebras, structural causal models, and quantified modal logic, including searches for Lean formalizations. The results identify established overlap. In particular, the de dicto and de re distinction in KTA4 has an [existing Lean treatment](https://marisstella.app/writing/anderson-godel-de-re-de-dicto-actualist/). No priority claim is made for the remaining statements. A search cannot establish that a theorem has never been formalized.

The experiment records cite the closest sources found and describe the specific statements checked here. Further work should identify an unresolved question before expanding the formalization.

## Exploratory direction · A3 proof transfer

[Proof transfer across interpretations](experiments/05-proof-transfer-brief.md) and the [evaluation plan](experiments/05-proof-transfer-evaluation.md) test whether local models recognize preserved, refuted, and inconsistent premise changes checked against [`A3ProofTransfer.lean`](experiments/A3ProofTransfer.lean).

See the [A3 research summary](research-summary.md) for the clean 192-row `05` results (default and reversed label-order controls), the 96-row cross-family `05` check (`phi4:14b`, `mistral-small3.2:24b`), the 48-row `06` feedback comparison, the 64-row `07` epistemic calibration run, and the `08`–`14` behavioral dissection, readout/wording/cross-family controls, structured-JSON policy handoff, and native RL `<think>` evaluation ([`08`](experiments/08-evidence-source-results.md), [`09`](experiments/09-scope-verdict-results.md), [`10`](experiments/10-scope-rule-results.md), [`11`](experiments/11-evidence-handoff-results.md), [`12`](experiments/12-readout-and-family-controls-results.md), [`13`](experiments/13-structured-extraction-handoff-results.md), [`14`](experiments/14-rl-thinking-a3-verdicts-results.md)). The paired Lean weight-space stress tests live in [`src/platos-weight-space/`](../platos-weight-space/cognitive-core-synthesis.md), and the out-of-domain software-verification transfer and synthesis live in [`src/grounded-agent-architecture/`](../grounded-agent-architecture/externalized-boundary-synthesis.md). Ollama runners use the shared [`src/ollama_client.py`](../ollama_client.py) helper.
