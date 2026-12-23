# A2 · Deterministic verification of live evidence search

Full traversal of the supplied records solved every case in the replay. Here the records begin hidden. The question is whether a model can collect enough evidence for the same kind of check under a request budget. [Certificate replay](08-certificate-replay.md)

## Design

Reuse the six scenarios from the certificate experiment. Each has a valid and a wrong-pair version with two reports that trace to separate readings. The model starts with the IDs of the reports and an unrelated record. A request can reveal a record and expose another ID. Each report requires two record requests to reach its reading, so a four-request budget is sufficient if every request contributes to the trace.

Run `qwen3.5:4b` and `qwen3.5:9b` with the same settings and use the plain interaction from the bounded search. Both the model and checker see only the records the model actually requests. The checker follows the disclosed report links and checks that the certificate names the two terminal readings. Compare with a deterministic acquisition policy that follows the report links in order under the same budget. The policy uses the records exposed after each request.

Score the two verdicts on valid recognition and false independence. Also count completed traces, wasted requests, and abstention after an incomplete trace. Distinguish a sufficient record set followed by a wrong verdict from a budget exhausted without sufficient evidence.

## Results

Both models completed 12 sessions with valid response formats. Each had six valid pairs and six wrong-pair controls.

| Acquisition and decision rule | Both paths retrieved | Valid independence | False independence | Correct labels |
|---|---:|---:|---:|---:|
| 4B acquisition, model verdict | 2/12 | 1/6 | 1/6 | 6/12 |
| 4B acquisition, deterministic check | 2/12 | 1/6 | 0/6 | 7/12 |
| 9B acquisition, model verdict | 4/12 | 2/6 | 2/6 | 6/12 |
| 9B acquisition, deterministic check | 4/12 | 2/6 | 0/6 | 8/12 |
| Deterministic traversal and check | 12/12 | 6/6 | 0/6 | 12/12 |

The checker corrected all three false independence claims. Each came after the model had retrieved both source paths and a certificate that named a different pair. The checker recovered no additional valid cases because every missed valid case had an incomplete trace. Both models answered `unknown` in every session with an incomplete trace.

The 4B model spent 40 requests, and the 9B model spent 48. Each made 10 requests for unavailable IDs. In 19 of those 20 requests, the ID was a terminal reading mentioned in the evidence. A terminal reading identifies an observation and exposes no further record. The deterministic policy followed the available source links and completed each trace in four requests.

This comparison uses the same six graph patterns as the certificate study. For these explicit links and a budget that exactly fits the paths, deterministic acquisition succeeds by construction if it follows the references. The model runs measure whether the models do so under the same interface and budget. [Full transcripts and deterministic decisions](09-ollama-verified-search-results.jsonl)

The [query constraint comparison](10-query-constraints.md) tests whether enforcing a menu of retrievable records addresses the unavailable-ID requests.

## Reproduction

```sh
python3 src/agrippa-justification/experiments/09-ollama-verified-search.py /tmp/agrippa-verified-search.jsonl
```
