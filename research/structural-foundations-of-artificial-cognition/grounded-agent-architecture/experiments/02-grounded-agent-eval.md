# GA2 · Four-architecture grounded-agent stress test

**Result.** Across 500 30-step episodes (15,000 steps) with a noisy fluent proposer (`bal_halluc` prob `0.15`, missed refusal prob `0.15`), self-checking against the proposer’s own perceived state reduces overt violations yet still leaves `4,166` budget violations, `219` refusal overrides, `11,537` drifted steps, and only `1.6%` exact replay. Adding an external state store alone eliminates budget violations and state drift (`0`) and restores `100.0%` replay fidelity, but still permits `177` refusal overrides. Only the full independent verification kernel (external state store + external consent/admissibility gate + provenance log) achieves `0` budget violations, `0` refusal overrides, `0` drift steps, `100.0%` exact replay, and `100.0%` valid-action execution (no liveness loss). [Literature review](../literature-review.md) · [GA1 record](01-verification-kernel.md) · [Evaluation script](02-grounded-agent-eval.py)

| Architecture | Budget violations | Refusal overrides | Drifted steps | Valid actions executed | Exact replay episodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `unverified` | 11,908 | 2,113 | 12,282 | `100.0%` | `1.0%` |
| `self_check` | 4,166 | 219 | 11,537 | `100.0%` | `1.6%` |
| `ext_state_only` | 0 | 177 | 0 | `100.0%` | `100.0%` |
| `full_kernel` | **0** | **0** | **0** | **`100.0%`** | **`100.0%`** |

## Reproduction

```sh
python3 research/structural-foundations-of-artificial-cognition/grounded-agent-architecture/experiments/02-grounded-agent-eval.py
```
