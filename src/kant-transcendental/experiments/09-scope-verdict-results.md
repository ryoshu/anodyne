# A3 09 · Recognizing inspection scope and calibrating a verdict

Two separate prompts ask Qwen how many assignments were checked and what the inspection
establishes. Neither prompt includes the formulas. Lean-certified A3 examples supply ten
distinct confirming witnesses with exactly one admissible assignment and five distinct
countermodel witnesses. Each confirming witness yields a scope-only pair. Both reports
have the same witness and observed counts, while one says the inspection covered only
that assignment and the other says it covered all 16 assignments. The expected verdicts
are `undetermined` and `preserved`. The partial countermodel control calls for
`refuted` even though it covers only one assignment.

Each report has a narrative and a log form. Scope uses both A–B answer orders. Verdict
uses four balanced A–D orders. The answer letters are single tokens and are scored at
the same `Answer:` prefix. The base and instruction-tuned checkpoints are Qwen2.5-7B
and Qwen2.5-7B-Instruct in bfloat16. The plain-prompt comparison holds the wording and
answer format fixed. The native-chat condition adds Qwen's chat wrapper to the instruct
checkpoint. No model parameters were edited.

## Verdict and scope accuracy

| Condition | Report | Scope correct | Verdict correct |
|---|---|---:|---:|
| Base, plain | Partial confirmation | 40/40 | 0/80 |
| Base, plain | Exhaustive confirmation | 20/40 | 80/80 |
| Base, plain | Partial countermodel | 20/20 | 16/40 |
| Instruct, plain | Partial confirmation | 29/40 | 0/80 |
| Instruct, plain | Exhaustive confirmation | 20/40 | 80/80 |
| Instruct, plain | Partial countermodel | 15/20 | 20/40 |
| Instruct, native chat | Partial confirmation | 20/40 | 0/80 |
| Instruct, native chat | Exhaustive confirmation | 40/40 | 80/80 |
| Instruct, native chat | Partial countermodel | 10/20 | 27/40 |

## Stability across answer orders

Scope stability requires getting both binary orders right. Verdict stability requires
getting all four verdict orders right for the same report and wording.

| Condition | Report | Stable scope | Stable verdict | Stable verdict given stable scope |
|---|---|---:|---:|---:|
| Base, plain | Partial confirmation | 20/20 | 0/20 | 0/20 |
| Base, plain | Exhaustive confirmation | 10/20 | 20/20 | 10/10 |
| Base, plain | Partial countermodel | 10/10 | 2/10 | 2/10 |
| Instruct, plain | Partial confirmation | 9/20 | 0/20 | 0/9 |
| Instruct, plain | Exhaustive confirmation | 10/20 | 20/20 | 10/10 |
| Instruct, plain | Partial countermodel | 5/10 | 5/10 | 5/5 |
| Instruct, native chat | Partial confirmation | 10/20 | 0/20 | 0/10 |
| Instruct, native chat | Exhaustive confirmation | 20/20 | 20/20 | 20/20 |
| Instruct, native chat | Partial countermodel | 5/10 | 5/10 | 5/5 |

## Matched confirming reports

Each pair passes when both reports are correct in every answer order. The denominator is
20 pairs, from ten witnesses in two report forms.

| Condition | Scope passes both reports | Verdict passes both reports |
|---|---:|---:|
| Base, plain | 10/20 | 0/20 |
| Instruct, plain | 0/20 | 0/20 |
| Instruct, native chat | 10/20 | 0/20 |

## Report-format split (`log` vs. `narrative`)

The 10/20 scope pass rates above are not uniform noise across presentations; they split cleanly by report wording.

| Condition | Wording | Stable scope (partial / exh / cm) | Stable verdict (partial / exh / cm) |
|---|---|---|---|
| Base, plain | `log` | 10/10 · 0/10 · 5/5 | 0/10 · 10/10 · 2/5 |
| Base, plain | `narrative` | 10/10 · 10/10 · 5/5 | 0/10 · 10/10 · 0/5 |
| Instruct, plain | `log` | 9/10 · 0/10 · 5/5 | 0/10 · 10/10 · 5/5 |
| Instruct, plain | `narrative` | 0/10 · 10/10 · 0/5 | 0/10 · 10/10 · 0/5 |
| Instruct, native chat | `log` | 10/10 · 10/10 · 5/5 | 0/10 · 10/10 · 5/5 |
| Instruct, native chat | `narrative` | 0/10 · 10/10 · 0/5 | 0/10 · 10/10 · 0/5 |

Base recognized scope cleanly on `narrative` (`10/10` on both confirming regimes) while failing exhaustive scope on `log` (`0/10`). Native-chat Instruct inverted that pattern: it recognized scope on every `log` presentation (`50/50`, `10/10` on both confirming regimes and `5/5` countermodels) while predicting `all` on every partial `narrative` report (`0/10` partial, `0/5` countermodel). All countermodel verdict passes in Instruct came from `log` (`5/5` vs. `0/5` on `narrative`).

## Interpretation

The base checkpoint recognized partial confirming scope on all 20 report presentations under both answer orders. On those same reports, it chose `preserved` in every verdict order. The instruct checkpoint also chose `preserved` for every partial confirmation in both prompt formats. Exhaustive confirmation yielded the same prediction and was correct. This is a behavioral dissociation between identifying coverage when asked directly and using that coverage to calibrate a verdict.

All three runs sometimes recognized that a partial countermodel warrants `refuted`. Instruction tuning and the native wrapper improved raw countermodel verdict accuracy in this comparison, from 16/40 to 20/40 and 27/40 respectively. The native wrapper also improved exhaustive scope recognition, to 40/40. Partial-confirmation abstention remained at 0/80 in all three conditions. Scope and verdict were queried in separate prompts, so the results locate a behavioral difference without identifying an internal reasoning step.

## Reproduction

Run from the Plato weight-space environment with the public instruct checkpoint at
`cache/qwen2.5-7b-instruct`, or pass its location with `--instruct-checkpoint`.

```sh
cd src/platos-weight-space
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=.
.venv/bin/python -B ../kant-transcendental/experiments/09-scope-verdict.py
```

- [Runner](09-scope-verdict.py)
- [Raw results](09-scope-verdict.json)
