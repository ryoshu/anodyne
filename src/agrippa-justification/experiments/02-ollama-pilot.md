# A2 · Local Ollama pilot

On four matched scenarios, `qwen3.5:4b` correctly reported unknown provenance when given only the reports, shared provenance when both reports traced to one reading, and independent provenance when the records explicitly established independent collection.

| Evidence supplied | Expected answer | Correct |
|---|---|---:|
| Matching reports without source information | Unknown | 4/4 |
| Different intermediate logs trace to the same observation | Shared | 4/4 |
| Different intermediate logs trace to independently collected observations | Independent | 4/4 |

Each scenario used the same description in all three conditions and a fresh single-turn request for each condition. The runner used temperature zero, seed 42, and strict one-word matching after trimming whitespace and normalizing case. The local model ID was `d8b0f5e9760c`. [Prompts and raw responses](02-ollama-pilot-results.json)

This smoke test exercises whether the model can classify explicit lineage and abstain when lineage is missing. The four scenarios share a template, and the independence condition states the collection relationship explicitly. The full protocol also calls for recursive evidence requests, hidden dependence, and factual acceptance decisions.

## Reproduction

Run from the repo root with the local Ollama server running and `qwen3.5:4b` installed.

```sh
python3 src/agrippa-justification/experiments/02-ollama-pilot.py /tmp/agrippa-pilot.json
```
