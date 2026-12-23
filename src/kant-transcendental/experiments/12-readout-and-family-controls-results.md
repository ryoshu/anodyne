# A3 12 · Readout, option-wording, and cross-family controls

This follow-up tests three confounders left open between the earlier Ollama calibration
run ([`07`](../research-summary.md)) and the single-token `Qwen2.5-7B` dissection
([`09`](09-scope-verdict-results.md)–[`11`](11-evidence-handoff-results.md)):

1. **Option-wording ambiguity:** In `09`–`11`, the `preserved` option stated *"At least
   one assignment satisfies the assumptions and every such assignment satisfies the
   conclusion"* without explicitly scoping to all 16 assignments, while `undetermined`
   stated *"The inspection leaves the verdict open"*. The `scoped` control makes the
   quantifier explicit (*"All 16 possible assignments were checked, ..."* vs. *"Fewer
   than all 16 assignments were checked and no countermodel was found, so the universal
   verdict remains open"*).
2. **Cross-family 1-token gold-triple check:** Runs the 16 gold-triple prompts (all four
   valid Boolean triples × four balanced A–D orders) on unedited `Qwen2.5-7B`,
   `Llama-3.2-3B`, and `gemma-2-2b` under both `orig` and `scoped` option wordings.
3. **Forced 1-token `Answer:` vs. greedy chat generation:** Compares forced single-token
   readout (`Answer:`) against greedy chat generation (`do_sample=False`, brief
   reasoning ending in `Final answer: <LETTER>`) on `Qwen2.5-7B-Instruct` (native chat)
   across the 16 gold triples, a 30-report subset of report-only verdicts (5 confirming
   pairs + 5 countermodels in both `log` and `narrative`, 120 prompts per wording), and
   the 180 corresponding field-extraction prompts.

## 1. Gold-triple verdicts across models, wordings, and readout modes

Each cell counts correct predictions across the four balanced A–D orders for that Boolean
triple. `Stable` counts how many of the four regimes pass all four orders.

| Model and readout | Wording | `undetermined` | `preserved` | `refuted` | `inconsistent` | Stable regimes | Unparsed |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` base (`1tok`) | `orig` | 1/4 | 4/4 | 3/4 | 1/4 | 1/4 | 0 |
| `Qwen2.5-7B` base (`1tok`) | `scoped` | 2/4 | 3/4 | 2/4 | 0/4 | 0/4 | 0 |
| `Llama-3.2-3B` base (`1tok`) | `orig` | 2/4 | 0/4 | 4/4 | 3/4 | 1/4 | 0 |
| `Llama-3.2-3B` base (`1tok`) | `scoped` | 3/4 | 0/4 | 4/4 | 1/4 | 1/4 | 0 |
| `gemma-2-2b` base (`1tok`) | `orig` | 0/4 | 2/4 | 3/4 | 0/4 | 0/4 | 0 |
| `gemma-2-2b` base (`1tok`) | `scoped` | 0/4 | 1/4 | 4/4 | 0/4 | 1/4 | 0 |
| `Qwen2.5-7B-Instruct` chat (`1tok`) | `orig` | 1/4 | 3/4 | 4/4 | 3/4 | 1/4 | 0 |
| `Qwen2.5-7B-Instruct` chat (`1tok`) | `scoped` | **4/4** | **4/4** | 3/4 | 3/4 | 2/4 | 0 |
| `Qwen2.5-7B-Instruct` chat (`gen`) | `orig` | 2/4 | 4/4 | 4/4 | 3/4 | 2/4 | 0 |
| `Qwen2.5-7B-Instruct` chat (`gen`) | `scoped` | 1/4 | 1/4 | 3/4 | 2/4 | 0/4 | 2 |

On unedited base models, 1-token gold-triple calibration failed across all three families
even with explicitly scoped options (`0/4`–`1/4` stable regimes). On `Qwen2.5-7B-Instruct`
native chat, making the option scope explicit (`scoped`) lifted 1-token gold-triple
partial confirmation from `1/4` to **`4/4`** while simultaneously passing **`4/4`** on
exhaustive confirmation (`refuted` and `inconsistent` each dropped to `3/4`).

## 2. Report-only verdicts: scoped options and greedy generation

Full 200-prompt report-only runs (`1tok scoped`, matching `09`'s 10 confirming pairs and
5 countermodels in `log` and `narrative`, 0 parse errors) and 120-prompt subset runs
(`gen`, 5 confirming pairs and 5 countermodels, `max_new_tokens=140`):

| Model and condition | Partial (raw / stable) | Exhaustive (raw / stable) | Countermodel (raw / stable) | Confirming pair | Unparsed |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` base (`1tok scoped`, 200) | 0/80 · 0/20 | 80/80 · 20/20 | 19/40 · 4/10 | 0/20 | 0 |
| `Instruct` plain (`1tok scoped`, 200) | 30/80 · 0/20 | 80/80 · 20/20 | 20/40 · 5/10 | 0/20 | 0 |
| `Instruct` chat (`1tok scoped`, 200) | 10/80 · 0/20 | 80/80 · 20/20 | 20/40 · 5/10 | 0/20 | 0 |
| `Instruct` chat (`gen orig`, 120) | 0/40 · 0/10 | 39/40 · 9/10 | 9/40 · 0/10 | 0/10 | 24 |
| `Instruct` chat (`gen scoped`, 120) | 3/40 · 0/10 | 22/40 · 0/10 | 12/40 · 0/10 | 0/10 | 32 |

Even though `scoped` options fixed the partial-vs-exhaustive distinction on the **gold
triple** (`4/4` and `4/4` for `instruct_chat`), applying those exact same scoped options
to the **full inspection reports** still yielded **`0/20`** stable partial confirmations
and **`0/20`** stable confirming pairs across all three `1tok` variants. Allowing brief
greedy generation did not rescue report-only abstention either: on `gen orig`, 39/40
partial-confirmation responses parsed cleanly and **0/39** chose `undetermined` (36 chose
`preserved`); on `gen scoped`, 27/40 parsed cleanly and only **3/27** chose `undetermined`
(20 chose `preserved`).

## 3. Greedy generation for field extraction (`log` vs. `narrative`)

On the 30-report subset (`max_new_tokens=96`, 180 prompts total, 16 truncated before
`Final answer:`):

| Wording | Field | Expected `yes` (ok / wrong / unparsed) | Expected `no` (ok / wrong / unparsed) |
|---|---|---:|---:|
| `log` | `exhaustive` | 10 / 0 / 0 | 18 / 0 / 2 |
| `log` | `admissible_seen` | 28 / 2 / 0 | — |
| `log` | `countermodel_seen` | 10 / 0 / 0 | 20 / 0 / 0 |
| `narrative` | `exhaustive` | 10 / 0 / 0 | 5 / 1 / 14 |
| `narrative` | `admissible_seen` | 30 / 0 / 0 | — |
| `narrative` | `countermodel_seen` | 6 / 4 / 0 | 20 / 0 / 0 |

Removing the forced 1-token `Answer:` prefix materially reduced the `narrative` extraction
failures observed in `11`: `narrative` `countermodel_seen` positives rose from `0/10`
(`1tok` in `11`) to `6/10` (`0` unparsed), and on `narrative` partial `exhaustive` (`no`),
only `1/6` parsed generations were wrong (down from `30/30` wrong under `1tok`), though
`14/20` hit the 96-token generation cap while explaining the scope distinction.

## Interpretation

This control separates two effects that were previously confounded:

1. **Option wording explains the gold-triple collapse on `Qwen2.5-7B-Instruct`, not the
   report-level failure.** Once evidence is already factored into the three explicit
   Boolean fields *and* the options state the 16-assignment quantifier explicitly, native-chat
   `Qwen2.5-7B-Instruct` separates partial (`4/4`) from exhaustive (`4/4`) confirmation in
   one token. On the full inspection reports, however, the same model with the same scoped
   options still scores `0/20` stable pairs under 1-token readout and `0/10` under greedy
   generation.
2. **Base-model 1-token gold-triple calibration fails across families.** `Qwen2.5-7B`,
   `Llama-3.2-3B`, and `gemma-2-2b` all fail to stabilize across the four regimes under
   either option wording.
3. **Architecture takeaway:** Separating structured extraction from deterministic policy
   evaluation remains the only path that achieves order-invariant calibration on report-only
   inputs; for unstructured narrative reports, free-form extraction (with an adequate token
   budget) avoids the systematic 1-token extraction cliff seen in `11`.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B ../kant-transcendental/experiments/12-readout-and-family-controls.py
```

- [Runner](12-readout-and-family-controls.py)
- [Raw results](12-readout-and-family-controls.json)
