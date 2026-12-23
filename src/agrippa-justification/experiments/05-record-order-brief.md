# A2 follow-up · Record order and distractor position

**Status.** Run completed. [Results](05-record-order-results.md)

The fixed-evidence comparison reversed the report and source records and moved the unrelated record from last to first. Every correct shared-source judgment disappeared after reversal. Certified independence failed in both orders. [Fixed-evidence results](04-fixed-evidence.md)

## Design

Cross two factors on the same evidence cases. Keep each report and its source adjacent, keep the two report groups in the same order, and change only the order within each group and the position of the unrelated record.

| Order within each report group | Unrelated record first | Unrelated record last |
|---|---|---|
| Report before source | Run | Run |
| Source before report | Run | Run |

Start with the plain presentation and the same model, decoding settings, instructions, identifiers, and expected labels as the fixed-evidence comparison. Include the original order and full reversal as reference presentations. The original reversal also swapped the two report groups, which the four new conditions hold fixed. Use the previous cases as a diagnostic panel and repeat the comparison on new cases before estimating how broadly it holds.

Report paired label changes by case and by expected label. Compare report order at each distractor position, and distractor position at each report order. Score unsupported independence and abstention despite sufficient evidence separately. Verify that a deterministic graph traversal gives the same expected label across all permutations. If certified independence remains poor in every cell, examine how the model interprets the certificate in a separate comparison.

## Related results in Anodyne

- Plato’s Weight Space compared reversed and shuffled edit orders and used frozen versus dynamic keys to isolate a source of path dependence. Its intervention changed the order of weight updates. Here the model weights stay fixed and the order of evidence in the prompt changes. [Path-dependence results](../../platos-weight-space/README.md#key-results)
- Doctor Sleep’s fixed and adaptive freeze schedules performed differently across three permutations of the same 4,000 facts. Its paired comparisons reused the same question panel and training inputs within each edit order. The parallel here is comparing paired outcomes across permutations of the same items. [Freeze timing experiment](../../doctor-sleep/README.md#part-7-experiment) · [Results summary](../../doctor-sleep/NEXT_STEPS.md)
