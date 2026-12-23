# A3 · Checked feedback versus a blind retry

Replay the direct responses on the four equivalent, four refuted, and four inconsistent variants per model. Both conditions see the same original question and response. A blind retry asks the model to reconsider. The checked condition also provides one assignment from the Lean-verified lists or a report that the admissible list is empty.

For a refuted variant the assignment is a countermodel. For an equivalent variant it is a single admissible example that satisfies the conclusion. For inconsistent premises the feedback reports the exhaustive emptiness check. A single confirming example leaves the universal claim open. The comparison measures whether a model uses supplied evidence differently from a request to reconsider. The countermodel and emptiness feedback supply decisive evidence by design.

## Reproduction

```sh
python3 src/kant-transcendental/experiments/06-ollama-transfer-feedback.py /tmp/kant-transfer-feedback.jsonl
```
