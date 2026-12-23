# A2 · Constrain the evidence request menu

In the live search, models spent most wasted requests on reading IDs that were never retrievable records. This test asks whether enforcing the available actions at decoding time improves evidence acquisition under the same four-request budget. [Verified search](09-verified-search.md)

## Design

Replay six scenarios with valid and wrong-pair certificates on both Qwen models. Both arms receive identical instructions, response fields, and action menus at the same state. A menu contains all three final labels and only the record IDs currently available and unqueried. The free arm uses a schema with a string field. The constrained arm adds an enum of authorized choices to that field. The harness rejects out-of-menu requests and charges them against the budget. A chosen final label ends the session. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

Count illegal choices, completed traces, and correct model and verifier verdicts. The verifier uses the same acquired records as the model. The study tests whether the decoder constraint helps beyond showing the menu in the prompt. The earlier search used a different response interface, so comparisons with that run are descriptive.

## Results

The 48 sessions completed with valid response formats. Each arm covers six valid pairs and six wrong-pair controls.

| Model | Choice field | Out-of-menu requests | Complete traces | Stopped early with an incomplete trace | Correct model labels | Correct verified labels |
|---|---|---:|---:|---:|---:|---:|
| 4B | Free | 2 | 0/12 | 12/12 | 6/12 | 6/12 |
| 4B | Constrained | 0 | 0/12 | 12/12 | 6/12 | 6/12 |
| 9B | Free | 0 | 2/12 | 10/12 | 2/12 | 7/12 |
| 9B | Constrained | 0 | 2/12 | 10/12 | 2/12 | 7/12 |

In both 4B harbor cases, the free condition tried to query a terminal observation. The constrained condition selected the second report instead, then stopped before retrieving its source. All 4B sessions ended with an `unknown` verdict.

The 9B model made identical choices in both arms. It answered `shared` without issuing any request in ten cases. The verifier returned `unknown` on those empty traces. In the two sessions where the model retrieved both paths, it correctly distinguished the valid certificate from the wrong-pair certificate. Neither model claimed independence with a wrong-pair certificate.

The action constraint eliminated the observed invalid requests while leaving early stopping available. It produced no additional complete traces or correct labels in this comparison. The cases reuse one small family of graphs with explicit source links and one run per prompt. [Transcripts and results](10-ollama-query-constraint-results.jsonl)

## Reproduction

```sh
python3 src/agrippa-justification/experiments/10-ollama-query-constraints.py /tmp/agrippa-query-constraints.jsonl
```
