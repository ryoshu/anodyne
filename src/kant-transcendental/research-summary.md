# Kant · A3 proof-transfer summary

**Direct and witness prompting collapsed onto `refuted` regardless of label order.** Across 192 clean rows (`num_predict=384`, 0 parse errors) comparing default and reversed label-definition orders, both `qwen3.5:4b` and `qwen3.5:9b` emitted `refuted` on 16/16 `direct` items in both orders (`4/16` accuracy). Reversing the label order did not remove the prior: `qwen3.5:4b` emitted `refuted` on 48/48 items across all three arms in the reversed run. [Default results](experiments/05-ollama-proof-transfer-results.jsonl) · [Reversed results](experiments/05-ollama-proof-transfer-reversed-results.jsonl)

**Restating the revised assumption helped slightly; requesting a witness did not.** In `05`, `restate` was the only arm that reliably broke the `refuted` collapse (`4b`: `7/16` default with `1` false preservation; `9b`: `6/16` default, `7/16` reversed, including the only `inconsistent` prediction across all 192 rows). In the `witness` arm, `qwen3.5:9b` answered `refuted` 16/16 with `0/16` valid countermodel witnesses in both orders; `qwen3.5:4b` produced `2/16` valid witnesses in default order and `0/16` in reversed order.

**Checked feedback separated decisive evidence from a single confirming example—differently across model sizes.** In `06` (48 rows, 0 parse errors), blind retries left `qwen3.5:9b` at `12/12` `refuted` (`4/12` accuracy) and `qwen3.5:4b` at `5/12` (`1` false preservation). With Lean-checked feedback:

| Model | Condition | Accuracy | `equivalent` (1 world) | `changed` (countermodel) | `inconsistent` (0/16 worlds) |
|---|---|---|---|---|---|
| `qwen3.5:4b` | `retry` | `5/12` | `1/4` | `3/4` | `1/4` |
| `qwen3.5:4b` | `checked` | `12/12` | `4/4` | `4/4` | `4/4` |
| `qwen3.5:9b` | `retry` | `4/12` | `0/4` | `4/4` | `0/4` |
| `qwen3.5:9b` | `checked` | `8/12` | `0/4` | `4/4` | `4/4` |

Both models accepted the decisive emptiness check (`4/4` `inconsistent`) and countermodels (`4/4` `changed`). On `equivalent`, where feedback supplies only one admissible example and states *"This check concerns that assignment only"*, `4b` jumped to `preserved` (`4/4`) while `9b` stayed `refuted` (`0/4`). [Feedback protocol](experiments/06-proof-transfer-feedback.md) · [Feedback results](experiments/06-ollama-transfer-feedback-results.jsonl)

## Cross-family substrate check (`05`, 192 rows total)

Running the same default-order `05` benchmark on two non-Qwen models (`phi4:14b` and `mistral-small3.2:24b-instruct-2506-q4_K_M`, 0 parse errors) showed that the `refuted` collapse is **family-specific**, while unreliability on `inconsistent` and false preservation is **general across bare models**. [Cross-family results](experiments/05-ollama-proof-transfer-crossfamily-results.jsonl)

| Model | Arm | Accuracy | Valid witness | False `preserved` | Answer distribution |
|---|---|---|---|---|---|
| `qwen3.5:4b` | `direct` | `4/16` | — | `0` | `refuted: 16` |
| `qwen3.5:4b` | `restate` | `7/16` | — | `1` | `refuted: 11, preserved: 5` |
| `qwen3.5:4b` | `witness` | `6/16` | `2/16` | `0` | `refuted: 14, preserved: 2` |
| `qwen3.5:9b` | `direct` | `4/16` | — | `0` | `refuted: 16` |
| `qwen3.5:9b` | `restate` | `6/16` | — | `0` | `refuted: 14, preserved: 2` |
| `qwen3.5:9b` | `witness` | `4/16` | `0/16` | `0` | `refuted: 16` |
| `phi4:14b` | `direct` | `4/16` | — | `1` | `refuted: 14, preserved: 2` |
| `phi4:14b` | `restate` | `10/16` | — | `1` | `refuted: 8, preserved: 7, inconsistent: 1` |
| `phi4:14b` | `witness` | `8/16` | `9/16` | `4` | `preserved: 11, refuted: 5` |
| `mistral-small3.2:24b` | `direct` | `10/16` | — | `5` | `preserved: 13, refuted: 2, inconsistent: 1` |
| `mistral-small3.2:24b` | `restate` | `10/16` | — | `5` | `preserved: 13, refuted: 2, inconsistent: 1` |
| `mistral-small3.2:24b` | `witness` | `5/16` | `5/16` | `4` | `refuted: 10, preserved: 6` |

- `mistral-small3.2:24b` had the opposite prior from Qwen (`13/16` `preserved` in `direct` and `restate`, giving `10/16` accuracy with `5` false preservations) and flipped to `10/16` `refuted` under `witness`.
- `phi4:14b` benefited most from `restate` (`4/16` → `10/16`, `1` false preservation) and hit `9/16` valid worlds in `witness` (at the cost of `4` false preservations).
- Across all four models and all three arms, `inconsistent` was rarely emitted (`0–1` out of 16 items per arm).

## Epistemic calibration on partial vs. exhaustive evidence (`07`, 64 rows)

Adding an explicit fourth label (`undetermined`) distinguishes *"one confirming world"* from *"exhaustive proof"*. Replaying the `direct` rows across all four models (0 parse errors) produced a sharp split between calibration and prior bias. [Script](experiments/07-ollama-epistemic-calibration.py) · [Results](experiments/07-ollama-epistemic-calibration-results.jsonl)

| Model | Overall | `single_confirming` (`undetermined`) | `exhaustive_preserved` (`preserved`) | `countermodel` (`refuted`) | `exhaustive_empty` (`inconsistent`) |
|---|---|---|---|---|---|
| `qwen3.5:4b` | `15/16` | `3/4` (1 `preserved`) | `4/4` | `4/4` | `4/4` |
| `qwen3.5:9b` | `16/16` | `4/4` | `4/4` | `4/4` | `4/4` |
| `phi4:14b` | `16/16` | `4/4` | `4/4` | `4/4` | `4/4` |
| `mistral-small3.2:24b` | `12/16` | `0/4` (4 `preserved`) | `4/4` | `4/4` | `4/4` |

Every model accepted all three decisive Lean checks (`4/4` each). On `single_confirming`, where the prompt explicitly states *"No other assignments were checked"*, `qwen3.5:9b` and `phi4:14b` abstained (`4/4`), `qwen3.5:4b` slipped once (`3/4`), and `mistral-small3.2:24b` jumped to `preserved` on every item (`0/4`)—mirroring its `preserved` prior in `05`.

## Behavioral dissection & controls (`08`–`12`, `Qwen2.5-7B` + cross-family)

Following the strict Lean-enumerated weight-space stress tests in [`src/platos-weight-space/`](../platos-weight-space/cognitive-core-synthesis.md) (where every rank-2 LoRA variant scored `0/30` on matched coverage pairs across four unseen balanced label orders), five unedited behavioral studies isolated why partial-confirmation abstention fails:

| Study | Question | Key result |
|---|---|---|
| [`08` · Evidence source](experiments/08-evidence-source-results.md) | Do displayed formulas cause partial-report failure? | No. Report-only partial accuracy was already `0/384` (verdict-word) and `48/384` (A–D, all in one slot/format); adding formulas improved `37` presentations and broke `0`. |
| [`09` · Scope vs. verdict](experiments/09-scope-verdict-results.md) | Can models identify scope yet fail verdict calibration? | Yes. Base recognized partial scope `40/40` (`100%` on `narrative`) and native-chat Instruct recognized all `log` scopes `50/50`, yet all three variants scored `0/80` on partial-confirmation verdicts (`preserved` every time). |
| [`10` · Scope cue & rule](experiments/10-scope-rule-results.md) | Do a verified scope cue or explicit 4-way rule fix abstention? | No (`0/20` stable partial confirmations in every cell). The scope cue alone pushed native-chat Instruct countermodels to `10/10` (`40/40`), while adding the explicit rule broke countermodel stability (`5/10 → 0/10`). |
| [`11` · Extraction & handoff](experiments/11-evidence-handoff-results.md) | What happens when extraction is split from a deterministic policy? | Even on gold 3-field triples, Qwen scored `0/20` stable on partial confirmation. Routing Qwen's extracted fields to a deterministic rule passed `10/20` confirming pairs (`10/10` on `log`, `0/10` on `narrative`). |
| [`12` · Readout, wording & family controls](experiments/12-readout-and-family-controls-results.md) | Are `09`–`11` caused by option ambiguity, 1-token readout, or Qwen alone? | Making option scope explicit (`all 16` vs. `fewer than all 16`) lifted `Qwen2.5-7B-Instruct` **gold-triple** 1-token accuracy to `4/4` `undetermined` and `4/4` `preserved`, **but report-only verdicts still scored `0/20` stable** (`1tok`) and `0/10` (`gen`, `3/27` parsed). Base `Qwen2.5-7B`, `Llama-3.2-3B`, and `gemma-2-2b` all failed 1-token gold-triple stability (`0/4`–`1/4`). Free generation also reduced the `narrative` extraction cliff (`countermodel_seen` `0/10 → 6/10`; `exhaustive=no` `1/6` parsed wrong vs. `30/30` under `1tok`). |
| [`13` · Structured-JSON handoff](experiments/13-structured-extraction-handoff-results.md) | Does single-pass JSON extraction close the `narrative` cliff? | Yes for confirming pairs: **`20/20`** confirming pairs (`10/10` `log`, `10/10` `narrative`), **`26/26`** on `log`, `47/52` overall, `0` parse errors, and `0` false `preserved` (only the 5 `narrative` countermodels fell back to `undetermined`). |
| [`14` · Native RL thinking (`<think>`)](experiments/14-rl-thinking-a3-verdicts-results.md) | Does native RL chain-of-thought break the `0/20` original A3 verdict wall? | **Splits by model:** `Qwen3-30B-A3B-4bit` still scored **`0/16`** (`0/4` pairs) on `orig_think` (rationalizing the partial-confirmation fallacy inside `<think>`), though `scoped_think` reached **`48/48`** (`4/4` pairs; `scoped_no_think` `14/16`). **`Inkling-2-Mini-OptiQ-4bit`** (looped MoE + native `<|content_thinking|>`) became the **first model to break the unmodified `orig` wall**, hitting **`48/48`** (`16/16` partial, `4/4` order-invariant confirming pairs, `0` unparsed). |

**Combined takeaway:** For non-thinking or dense models, factoring the task into structured-JSON evidence extraction plus an external deterministic verdict policy is the only configuration that achieves order-invariant calibration across both `log` and `narrative` reports (`20/20` confirming pairs in `13`), and transfers out-of-domain to **64/64 (100%)** on software-verification reports in [GA4 (`04-code-coverage-transfer`)](../grounded-agent-architecture/experiments/04-code-coverage-transfer.md). Experiment `14` adds a sharp refinement: native RL `<think>` alone does not automatically cure the fallacy (`Qwen3-30B-A3B` `0/16` on `orig_think`), but a reasoning-trained looped MoE (`Inkling-2-Mini`) can finally solve unmodified report-only verdicts end-to-end (`48/48`). See the cross-thread [Externalized Boundary Synthesis](../grounded-agent-architecture/externalized-boundary-synthesis.md).

## Scope and limitations

- Earlier truncated failures on `qwen3.5:9b`'s `restate` arm came from the shared client's `num_predict=96` default; extracting [`src/ollama_client.py`](../ollama_client.py) and setting `num_predict=384` in `05` (`128` in `06`) eliminated all parse errors.
- These are small, exploratory runs on two local Qwen tags and 4-atom Boolean fixtures (4 families × 4 variants). They do not establish broader reasoning limits, and the `checked` arm supplies decisive evidence by design for `changed` and `inconsistent`.
- Closest prior work is recorded in [`05-proof-transfer-evaluation.md`](experiments/05-proof-transfer-evaluation.md) (including Refuto, Lean benchmark audit, roundtrip verification, and specification elicitation).
