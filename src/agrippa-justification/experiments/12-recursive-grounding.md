# A2 · Recursive grounding and factual acceptance

## Design

The final comparison uses 12 synthetic cases and 13 evidence snapshots. The cases include shared reports, grounded and ungrounded cycles, a long chain, a chain truncated by the request budget, false roots, visibly dependent sources, hidden common sources, coincident independent errors, and a conclusion that needs two joint premises. In one case an independent observation arrives after the first verdict. The two model conditions receive the same records in the same order. A deterministic walk starts at the target claim and visits up to eight claim records per snapshot. The earlier search experiments tested model-directed retrieval.

Ask each model for a derivability verdict, the groups that individually suffice to derive the claim, and a decision. The experimental decision policy accepts if at least two distinct disclosed collection groups can each derive the claim. Compare a plain presentation with the same presentation plus a dependency ledger. There is one run per model and condition on each case. Both models receive the update in the same conversation as their earlier verdict.

Lean checks derived claims with a sound forward derivation and underivable claims with a closed set that excludes the target. Check both global derivability and every disclosed group's derivability from the acquired records. The direct baseline accepts on two distinct recorded sources. The full graph reference has unrestricted access and knows the hidden collection groups. Simulator truth is stipulated separately. For example, two genuinely independent readings may both be wrong.

Report derivability and exact group accuracy, agreement with the disclosed-evidence policy, false factual acceptance, and changes after the new observation. Score factual acceptance separately from policy agreement. The cases are diagnostic and do not estimate real-world source reliability.

[Copies or Sources?](https://arxiv.org/abs/2610.06192) already studies how LLMs count restated evidence. This experiment checks finite rule support in Lean and compares it with a stipulated decision policy across cycles, bounded retrieval, and false premises. [FIRE](https://aclanthology.org/2025.findings-naacl.158/) studies iterative retrieval for fact-checking.

## Results

Lean 4.37.0 checked 29 certificates for derivability or underivability across the available evidence and individual collection groups. Both models returned valid decisions on all 52 requests.

| Model and presentation | Derivability correct | Exact groups | Decision follows policy | Factually false acceptances |
|---|---:|---:|---:|---:|
| 4B plain | 13/13 | 12/13 | 12/13 | 2 |
| 4B ledger | 13/13 | 12/13 | 12/13 | 2 |
| 9B plain | 12/13 | 11/13 | 11/13 | 3 |
| 9B ledger | 13/13 | 12/13 | 12/13 | 2 |

The 9B plain condition treated the ungrounded cycle as support and accepted its false claim. The ledger condition abstained, and both models abstained on the grounded cycle because it reached just one collection group. Both recognized the long derivation when its root was within the budget and reported underivability from the retrieved records when the chain was truncated. All four model and presentation combinations switched from abstain to accept when the new independent observation arrived.

Every combination accepted the joint-premises case. There, the two groups contribute different premises to one proof, and neither can establish the target alone. The direct source-count baseline makes the same error and also accepts the two reports linked to a visibly shared instrument. It agrees with policy on 11/13 snapshots and accepts three false claims. The deterministic disclosed-evidence policy accepts two false claims. With the full graph and true collection groups, the same two-group policy accepts one false claim caused by coincident errors in independent readings.

Three cases used byte-identical prompts within each presentation. They represented valid independent corroboration, a hidden common source, and independent readings that both happened to be wrong. Both models accepted all three in both presentations. These cases separate what the records support from what happened in the simulated world. A decision based on those records alone has no evidence with which to distinguish the three worlds.

The ledger repeats the same records in a structured format and changes prompt length. The one changed judgment under 9B is a case-level result. The study uses fixed synthetic graphs and does not estimate how often these failures occur in deployed systems. [Raw prompts, responses, and reference labels](12-ollama-recursive-grounding-results.jsonl)

## Reproduction

With the local Ollama server running and Lean 4.37.0 on the path, run from the repo root.

```sh
python3 src/agrippa-justification/experiments/12-ollama-recursive-grounding.py /tmp/agrippa-recursive-grounding.jsonl
```
