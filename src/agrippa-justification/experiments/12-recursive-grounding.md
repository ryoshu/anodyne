# A2 · Recursive grounding and factual acceptance

## Design

The final comparison uses 12 synthetic cases and 13 evidence snapshots. The cases include shared reports, grounded and ungrounded cycles, a long chain, a chain truncated by the request budget, false roots, visibly dependent sources, hidden common sources, coincident independent errors, and a conclusion that needs two joint premises. In one case an independent observation arrives after the first verdict. The two model conditions receive the same records in the same order. A deterministic walk starts at the target claim and visits up to eight claim records per snapshot. The earlier search experiments tested model-directed retrieval.

Ask each model for a derivability verdict, the groups that individually suffice to derive the claim, and a decision. The experimental decision policy accepts if at least two distinct disclosed collection groups can each derive the claim. Compare a plain presentation with the same presentation plus a dependency ledger. There is one run per model and condition on each case. Both models receive the update in the same conversation as their earlier verdict.

Lean checks derived claims with a sound forward derivation and underivable claims with a closed set that excludes the target. Check both global derivability and every disclosed group's derivability from the acquired records. The direct baseline accepts on two distinct recorded sources. The full graph reference has unrestricted access and knows the hidden collection groups. Simulator truth is stipulated separately. For example, two genuinely independent readings may both be wrong.

Report derivability and exact group accuracy, agreement with the disclosed-evidence policy, false factual acceptance, and changes after the new observation. Score factual acceptance separately from policy agreement. The cases are diagnostic and do not estimate real-world source reliability.

[Copies or Sources?](https://arxiv.org/abs/2610.06192) already studies how LLMs count restated evidence. This experiment checks finite rule support in Lean and compares it with a stipulated decision policy across cycles, bounded retrieval, and false premises. [FIRE](https://aclanthology.org/2025.findings-naacl.158/) studies iterative retrieval for fact-checking.

## Reproduction

With the local Ollama server running and Lean 4.37.0 on the path, run from the repo root.

```sh
python3 src/agrippa-justification/experiments/12-ollama-recursive-grounding.py /tmp/agrippa-recursive-grounding.jsonl
```
