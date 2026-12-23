# A2 · Trace readings before judging independence

The 9B model answered `independent` on every certificate prompt, including every wrong-pair control. The 4B model missed most valid certificates. This experiment asks both models to report the reading each report uses and whether a single certificate names that exact pair before giving their final label. [Certificate format comparison](06-certificate-format.md)

## Design

Replay the 36 saved prompts for each model. Replace only the output instruction. Require the model to emit the two reading IDs, a Boolean indicating whether one certificate matches both IDs, and a final label, in that order. The evidence, record order, model tags, and decoding settings match the baseline runs.

Score the endpoint IDs in report order, certificate match, and final label separately. Compare false independence and valid-pair recognition against the saved one-label answers. Count correct labels with incorrect readings separately. The experiment changes the output request and generates intermediate answers in the same turn.

## Results

All 72 responses returned a valid final label. Each model saw the same 36 prompts as in its baseline run, apart from the new output request. Scoring the reading IDs requires that each ID be assigned to its corresponding report.

| Model and response | Valid independence | False independence on wrong pair | Correct labels | Correct ordered reading IDs | Correct IDs, certificate check, and label |
|---|---:|---:|---:|---:|---:|
| 4B, label only | 5/18 | 1/18 | 22/36 | — | — |
| 4B, with trace | 8/18 | 1/18 | 25/36 | 20/36 | 15/36 |
| 9B, label only | 18/18 | 18/18 | 18/36 | — | — |
| 9B, with trace | 13/18 | 1/18 | 30/36 | 28/36 | 26/36 |

The 9B model with tracing got all **12 final labels** right for sentence certificates, **11/12** for standalone JSON records, and **7/12** for embedded fields. On the one wrong-pair JSON failure, it reported the correct readings, `R37` and `R94`, then mistakenly indicated that a certificate covered them. The sentence condition had one correct label with the reading IDs swapped.

The 4B model improved by three labels. Ten of its 25 correct labels came with at least one misassigned reading ID. In one scenario it entered the reported water level instead of the two reading IDs. Scoring just the final label would miss those errors.

The structured output improved performance on these reused cases. The run changes the instructions and the generated response together, so it does not establish that the reported trace caused the final judgment. [All prompts and responses](07-ollama-certificate-tracing-results.jsonl)

The [deterministic replay](08-certificate-replay.md) checks where the model's proposed readings and certificate judgment can be verified independently.

## Reproduction

```sh
python3 src/agrippa-justification/experiments/07-ollama-certificate-tracing.py /tmp/agrippa-certificate-tracing.jsonl
```
