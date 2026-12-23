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

## Scope and limitations

- Earlier truncated failures on `qwen3.5:9b`'s `restate` arm came from the shared client's `num_predict=96` default; extracting [`src/ollama_client.py`](../ollama_client.py) and setting `num_predict=384` in `05` (`128` in `06`) eliminated all parse errors.
- These are small, exploratory runs on two local Qwen tags and 4-atom Boolean fixtures (4 families × 4 variants). They do not establish broader reasoning limits, and the `checked` arm supplies decisive evidence by design for `changed` and `inconsistent`.
- Closest prior work is recorded in [`05-proof-transfer-evaluation.md`](experiments/05-proof-transfer-evaluation.md) (including Refuto, Lean benchmark audit, roundtrip verification, and specification elicitation).
