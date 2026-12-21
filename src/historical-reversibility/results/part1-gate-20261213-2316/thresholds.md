# Part 1 decision gate

Recorded before opening the main streams.

- Primary endpoint uses fact-averaged KL on held-out A paraphrases at 400 retained edits in the target-disjoint FP32 arm.
- The numerical tolerance is 0.001 nats. The independent pilot seeds 137 and 139 had FP32 replay floors of 0.000735 and 0.000608 nats. Both upper within-stream bootstrap bounds were below 0.001 nats.
- The minimum excess above that tolerance is 0.001 nats. This is an operational threshold for advancing to Part 2, set at one additional numerical-tolerance unit.
- Each of seeds 42, 43, and 44 must have a replay floor no higher than 0.001 nats and an observed divergence at least 0.002 nats. The gate runner reports an inconclusive outcome if a stream falls short on either condition.
