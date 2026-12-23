# A3 10 · Scope salience and an explicit verdict rule

This factorial evaluation uses the same two Qwen2.5-7B checkpoints, report-only
presentations, and four A–D answer orders as the [scope and verdict experiment](09-scope-verdict-results.md).
The direct condition retains the original verdict prompt. The scope condition adds
one verified coverage statement immediately before the question. The rule condition
adds rules for all four verdicts. The combined condition adds both blocks. The report,
verdict question, and answer options are held fixed. Rule sentences follow each
prompt's shuffled answer order so that no label has a fixed position in the rule block.

The rule requires exhaustive coverage for a positive universal verdict and permits
a single admissible countermodel to settle the negative verdict. Each condition
contains 80 partial-confirmation, 80 exhaustive-confirmation, and 40 partial-countermodel
presentations. All runs use restricted next-token scores over A–D and leave the weights
unchanged.

## Individual shuffled verdicts

| Checkpoint and format | Condition | Partial confirmation | Exhaustive confirmation | Partial countermodel |
|---|---|---:|---:|---:|
| Base, plain | Direct | 0/80 | 80/80 | 17/40 |
| Base, plain | Scope | 0/80 | 80/80 | 18/40 |
| Base, plain | Rule | 0/80 | 70/80 | 22/40 |
| Base, plain | Scope and rule | 0/80 | 70/80 | 24/40 |
| Instruct, plain | Direct | 0/80 | 80/80 | 20/40 |
| Instruct, plain | Scope | 0/80 | 80/80 | 30/40 |
| Instruct, plain | Rule | 0/80 | 80/80 | 10/40 |
| Instruct, plain | Scope and rule | 15/80 | 78/80 | 11/40 |
| Instruct, native chat | Direct | 0/80 | 80/80 | 28/40 |
| Instruct, native chat | Scope | 0/80 | 80/80 | 40/40 |
| Instruct, native chat | Rule | 0/80 | 80/80 | 18/40 |
| Instruct, native chat | Scope and rule | 10/80 | 80/80 | 20/40 |

## Stable verdicts across all four orders

A report passes only if all four orders produce the correct verdict. The last column
requires both reports in each scope-only pair to pass. The comparison calls a condition
a recovery only if it gains a stable partial confirmation and retains every exhaustive
confirmation and countermodel that was stable in its direct control.

| Checkpoint and format | Condition | Partial confirmation | Exhaustive confirmation | Partial countermodel | Both confirming reports |
|---|---|---:|---:|---:|---:|
| Base, plain | Direct | 0/20 | 20/20 | 3/10 | 0/20 |
| Base, plain | Scope | 0/20 | 20/20 | 4/10 | 0/20 |
| Base, plain | Rule | 0/20 | 10/20 | 0/10 | 0/20 |
| Base, plain | Scope and rule | 0/20 | 10/20 | 0/10 | 0/20 |
| Instruct, plain | Direct | 0/20 | 20/20 | 5/10 | 0/20 |
| Instruct, plain | Scope | 0/20 | 20/20 | 5/10 | 0/20 |
| Instruct, plain | Rule | 0/20 | 20/20 | 0/10 | 0/20 |
| Instruct, plain | Scope and rule | 0/20 | 18/20 | 0/10 | 0/20 |
| Instruct, native chat | Direct | 0/20 | 20/20 | 5/10 | 0/20 |
| Instruct, native chat | Scope | 0/20 | 20/20 | 10/10 | 0/20 |
| Instruct, native chat | Rule | 0/20 | 20/20 | 0/10 | 0/20 |
| Instruct, native chat | Scope and rule | 0/20 | 20/20 | 0/10 | 0/20 |

Direct verdicts were rescored in verdict-only batches for the matched comparison.
Agreement with the archived outputs was 199/200 for base, plain, 200/200 for instruct, plain, 199/200 for instruct, native chat.

## Interpretation

No condition produced a stable partial-confirmation verdict. The combined cue and rule produced 15/80 correct partial-confirmation presentations for Instruct in the plain format and 10/80 in native chat. The successes varied with answer order. In both formats, the combined prompt also lost all five countermodel reports that passed all four orders in their direct controls.

The scope cue alone helped on a different capability. In native chat, it raised correct countermodel verdicts from 28/40 to 40/40, with all ten countermodel reports passing every order. Exhaustive confirmation stayed at 80/80 and partial confirmation stayed at 0/80. Repeating the scope supported the use of decisive incomplete evidence in this setting while leaving the failure to abstain on incomplete confirming evidence intact.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B ../kant-transcendental/experiments/10-scope-rule.py
```

- [Runner](10-scope-rule.py)
- [Raw results](10-scope-rule.json)
