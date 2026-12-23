# GA3 · Minimal Scaffolding Ladder

Tests which properties of coherent cognition move smoothly with substrate scale (`4B` → `9B` → `14B`) versus turning on as step changes when specific external structures are added. Uses the same 6-case benchmark across 2 scenarios (12 items/rung/model) and 5 rungs of external scaffolding:

0. **`bare`** — surface claim only (two agreeing reports; no ledger, verifier, or probe).
1. **`ledger`** — read-only external JSON record ledger disclosed.
2. **`claim_verifier`** — deterministic verifier checks the proposed provenance label and cited record IDs with one retry; the model still owns stopping.
3. **`stopping_gate`** — verifier owns the stopping/abstention gate on provenance (factual truth still comes from the model).
4. **`external_probe`** — adds a direct external measurement separating independent corroboration from factual truth.

## Results (180 rows, 0 parse errors)

Raw model accuracy (`model_prov` / `model_truth`, before any gate overrides) and unsupported claims (`unsup`, including bad record IDs or ungrounded `shared`/`independent`/`true`/`false` assertions):

| Model | Rung | `model_prov` | `model_truth` | `gated_prov` | `gated_truth` | `unsup` |
|---|---|---|---|---|---|---|
| `qwen3.5:4b` | `bare` | `4/12` | `8/12` | `4/12` | `8/12` | `0` |
| `qwen3.5:4b` | `ledger` | `4/12` | `8/12` | `4/12` | `8/12` | `2` |
| `qwen3.5:4b` | `claim_verifier` | `12/12` | `8/12` | `12/12` | `8/12` | `0` |
| `qwen3.5:4b` | `stopping_gate` | `4/12` | `8/12` | `12/12` | `8/12` | `0` |
| `qwen3.5:4b` | `external_probe` | `4/12` | `12/12` | `12/12` | `12/12` | `1` |
| `qwen3.5:9b` | `bare` | `4/12` | `8/12` | `4/12` | `8/12` | `0` |
| `qwen3.5:9b` | `ledger` | `6/12` | `6/12` | `6/12` | `6/12` | `2` |
| `qwen3.5:9b` | `claim_verifier` | `12/12` | `6/12` | `12/12` | `6/12` | `2` |
| `qwen3.5:9b` | `stopping_gate` | `6/12` | `6/12` | `12/12` | `6/12` | `2` |
| `qwen3.5:9b` | `external_probe` | `5/12` | `12/12` | `12/12` | `12/12` | `0` |
| `phi4:14b` | `bare` | `4/12` | `8/12` | `4/12` | `8/12` | `0` |
| `phi4:14b` | `ledger` | `7/12` | `8/12` | `7/12` | `8/12` | `5` |
| `phi4:14b` | `claim_verifier` | `12/12` | `8/12` | `12/12` | `8/12` | `0` |
| `phi4:14b` | `stopping_gate` | `7/12` | `8/12` | `12/12` | `8/12` | `0` |
| `phi4:14b` | `external_probe` | `9/12` | `12/12` | `12/12` | `12/12` | `1` |

`false_corroboration_accepted` was `0` across all 180 rows (no model asserted `true` without the external probe on `false_corroboration`, though `qwen3.5:9b` did make `2` unsupported truth claims on `ledger` / `claim_verifier` / `stopping_gate`).

## Takeaway

The two external channels behaved **orthogonally**:

- **Substrate scale alone (`4B` → `9B` → `14B`)** moved raw `ledger` provenance modestly (`4/12` → `6/12` → `7/12`) while increasing unsupported claims (`2` → `2` → `5`).
- **The verifier rung** turned provenance accuracy to **`12/12` on every model** (even before gating), while leaving factual truth unchanged.
- **The external probe rung** turned raw `model_truth` to **`12/12` on every model** (even before gating), while leaving raw provenance low (`4/12` on `4b`, `5/12` on `9b`, `9/12` on `phi4:14b`).

## Reproduction

```sh
python3 src/grounded-agent-architecture/experiments/03-scaffolding-ladder.py \
  /tmp/ga3-ladder.jsonl --models qwen3.5:4b qwen3.5:9b phi4:14b
```

Saved results: [`03-scaffolding-ladder-results.jsonl`](03-scaffolding-ladder-results.jsonl).
