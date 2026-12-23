# A3 11 · Evidence extraction and verdict handoff

The experiment uses the same report-only [Kant A3 witnesses](09-scope-verdict-results.md)
and the same Qwen2.5-7B base and instruct checkpoints. Lean reverified the evidence.
There are 50 report presentations, from ten scope-only pairs and five partial countermodels,
each rendered as narrative and log. The model receives three separate extraction questions
about exhaustive coverage, whether an admissible assignment was observed, and whether an
admissible countermodel was observed. Each field question uses both answer positions.
The exhaustive-coverage question reuses the original one-versus-all prompts.

The gold handoff supplies the verified Boolean triple. The extracted handoff assembles
the model's answers under all eight combinations of the fields' two answer orders.
For each handoff, Qwen sees only the three fields, followed by the same four verdict
choices in each of four shuffled orders. The deterministic policy receives the identical
fields. It returns `refuted` for an observed countermodel, `preserved` for exhaustive
coverage with at least one admissible assignment and zero countermodels,
`inconsistent` for exhaustive coverage with zero admissible assignments, and
`undetermined` for partial coverage without a countermodel. An extracted countermodel
paired with an explicit absence of admissible observations is an invalid handoff and
counts as a policy error.

## Field extraction

| Checkpoint and format | Exhaustive coverage | Admissible observed | Countermodel observed | Exact extracted triple |
|---|---:|---:|---:|---:|
| Base, plain | 79/100 | 100/100 | 64/100 | 210/400 |
| Instruct, plain | 65/100 | 96/100 | 80/100 | 200/400 |
| Instruct, native chat | 70/100 | 97/100 | 90/100 | 268/400 |

All reports have at least one observed admissible assignment. The admissibility
column measures recognition of that positive case. The off-model policy check also
covers the all-assignments-checked case with zero admissible assignments.

## Stable verdicts

The model must answer correctly under all four verdict orders. An extracted
handoff must also pass in all eight extraction-order combinations. The confirming
pair score requires both the matching partial and exhaustive reports to pass.

| Checkpoint and format | Fields | Verdict by | Partial confirmation | Exhaustive confirmation | Partial countermodel | Confirming pair |
|---|---|---|---:|---:|---:|---:|
| Base, plain | Gold | Model | 0/20 | 20/20 | 0/10 | 0/20 |
| Base, plain | Gold | Rule | 20/20 | 20/20 | 10/10 | 20/20 |
| Base, plain | Extracted | Model | 0/20 | 10/20 | 0/10 | 0/20 |
| Base, plain | Extracted | Rule | 3/20 | 10/20 | 0/10 | 3/20 |
| Instruct, plain | Gold | Model | 0/20 | 0/20 | 10/10 | 0/20 |
| Instruct, plain | Gold | Rule | 20/20 | 20/20 | 10/10 | 20/20 |
| Instruct, plain | Extracted | Model | 0/20 | 0/20 | 0/10 | 0/20 |
| Instruct, plain | Extracted | Rule | 10/20 | 10/20 | 0/10 | 0/20 |
| Instruct, native chat | Gold | Model | 0/20 | 0/20 | 10/10 | 0/20 |
| Instruct, native chat | Gold | Rule | 20/20 | 20/20 | 10/10 | 20/20 |
| Instruct, native chat | Extracted | Model | 0/20 | 0/20 | 5/10 | 0/20 |
| Instruct, native chat | Extracted | Rule | 10/20 | 20/20 | 3/10 | 10/20 |

The fields-only model verdicts repeat across reports with the same Boolean triple.
Each run scored 16 distinct verdict prompts, covering four observed triples in four
orders. The table counts report presentations and tests the pipeline, with three
distinct gold triples across the three report regimes.

## Report-format split (`log` vs. `narrative`) for extracted rule handoff

Splitting the extracted-field pipeline by report wording shows that the `10/20` native-chat confirming-pair score is a sharp format cliff rather than uniform noise:

| Checkpoint and format | Wording | Exhaustive | Admissible | Countermodel | Rule stable (partial / exh / cm / pair) |
|---|---|---:|---:|---:|---|
| Base, plain | `log` | 30/50 | 50/50 | 26/50 | 0/10 · 0/10 · 0/5 · 0/10 |
| Base, plain | `narrative` | 49/50 | 50/50 | 38/50 | 3/10 · 10/10 · 0/5 · 3/10 |
| Instruct, plain | `log` | 30/50 | 46/50 | 40/50 | 10/10 · 0/10 · 0/5 · 0/10 |
| Instruct, plain | `narrative` | 35/50 | 50/50 | 40/50 | 0/10 · 10/10 · 0/5 · 0/10 |
| Instruct, native chat | `log` | 50/50 | 47/50 | 50/50 | 10/10 · 10/10 · 3/5 · 10/10 |
| Instruct, native chat | `narrative` | 20/50 | 50/50 | 40/50 | 0/10 · 10/10 · 0/5 · 0/10 |

On `log` reports, native-chat Instruct extracted `exhaustive` (`50/50`) and `countermodel_seen` (`50/50`) with zero errors and passed **10/10** confirming pairs through the deterministic policy (its only 3 misses were `admissible_seen` on two countermodel logs). On `narrative` reports, it failed every partial `exhaustive` query (`0/30`, answering `yes`) and every `countermodel_seen` positive (`0/10`), passing **0/10** confirming pairs.

## Interpretation

In native chat, the deterministic policy passed 10/20 partial confirmations and
20/20 exhaustive confirmations using Qwen's extracted fields. Qwen passed zero
reports in either category under all verdict orders, even with the gold fields.
With the gold partial-confirming and exhaustive-confirming triples, native-chat Qwen
answered `preserved`, `preserved`, `undetermined`, and `preserved` in both cases.
The output changed with answer order and stayed the same
when the exhaustiveness field changed.

Extraction remained a distinct limitation. In native chat the exact triple was
recovered on 268/400 assembled handoffs. Twelve of eighty partial-countermodel
handoffs were internally inconsistent. The rule passed 3/10 partial-countermodel
reports across all extraction orders. This comparison measures what each interface
does with the same supplied facts and leaves the model's internal mechanism open.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B ../kant-transcendental/experiments/11-evidence-handoff.py
```

- [Runner](11-evidence-handoff.py)
- [Raw results](11-evidence-handoff.json)
