# A2 · Independence certificate format

The record order follow-up found that the model never recognized certified independence. This comparison keeps each report immediately before its source and places the distractor last. It varies how the certificate is expressed. [Record order results](05-record-order-results.md)

## Design

Reuse the six scenarios from the order study. In each, two reports trace to distinct readings. Use a valid certificate for those readings and a matched certificate that substitutes a distractor reading for one of them. The distractor’s original certificate is present in every case and covers a different pair. The correct labels are `independent` and `unknown`.

Present the tested certificate as an `independent_of` field on the second reading, as a standalone JSON record, or as a standalone sentence. Both standalone certificates follow the second reading. Use identical instructions across formats and rotate their order across cases. The field condition uses the same evidence as the earlier order study for valid pairs. The instructions now describe all three formats.

Score recognized independence on valid cases, false independence on wrong-pair controls, and the number of scenarios where a format gets both labels right. Retain raw labels so abstention and incorrect claims of a shared source remain visible.

## Results

The local `qwen3.5:4b` model returned a valid label in all 36 requests.

| Certificate format | Valid pair recognized | False independence on wrong pair | Both labels right |
|---|---:|---:|---:|
| Field on reading | 0/6 | 0/6 | 0/6 |
| Standalone JSON record | 2/6 | 0/6 | 2/6 |
| Standalone sentence | 3/6 | 1/6 | 2/6 |

The field elicited `unknown` on all valid pairs. For valid pairs the JSON record failed on, it returned `shared` four times. The sentence also returned `shared` on three valid pairs. In the clinic case the sentence elicited `independent` for both the valid and wrong pair, while the JSON record distinguished them.

These cases show that presentation can recover some correct independence judgments. They also expose errors in matching a certificate to the two reports. Embedding the certificate changes its placement as well as its format. The two standalone conditions share a position, and the six scenarios reuse one graph pattern. [Raw prompts and responses](06-ollama-certificate-results.jsonl)

## Matched 9B comparison

The local `qwen3.5:9b` run used the same 36 prompts and decoding settings as the 4B run. The saved prompts and expected labels match exactly.

| Model | Valid pair recognized | False independence on wrong pair | Both labels right | Correct labels |
|---|---:|---:|---:|---:|
| `qwen3.5:4b` | 5/18 | 1/18 | 4/18 | 22/36 |
| `qwen3.5:9b` | 18/18 | 18/18 | 0/18 | 18/36 |

The 9B model answered `independent` on every prompt across all three certificate formats. The additional correct answers on valid cases therefore came with false independence claims on every wrong-pair control. This demonstrates a failure to distinguish the two conditions in this run. The comparison uses one response per prompt on six scenarios with a shared graph pattern. [9B raw prompts and responses](06-ollama-certificate-results-qwen9b.jsonl)

The [certificate tracing comparison](07-certificate-tracing.md) replays these prompts with explicit reading IDs and a check for a certificate that covers the pair.

## Reproduction

With the local Ollama server running, run from the repo root.

```sh
python3 src/agrippa-justification/experiments/06-ollama-certificates.py /tmp/agrippa-certificates.jsonl
python3 src/agrippa-justification/experiments/06-ollama-certificates.py --model qwen3.5:9b /tmp/agrippa-certificates-qwen9b.jsonl
```
