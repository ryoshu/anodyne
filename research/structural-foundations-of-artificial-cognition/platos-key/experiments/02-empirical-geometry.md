# PK2 · Multi-seed alignment, shear controls, and nullspace-projected interventions

**Result.** Across 10 independently trained 2-layer neural networks (`d = 8` bottleneck, 100% accuracy on all three 4-way factors of a `4 × 4 × 4 = 64` compositional dataset), learned hidden representations show near-zero raw cosine similarity (`−0.0088 ± 0.0936`) yet strong alignment under `GL(8)` regression (`R² = 0.8024 ± 0.0450`), exceeding orthogonal Procrustes (`0.6872 ± 0.0985`) and Linear CKA (`0.7475 ± 0.0725`). Applying a behavior-preserving `GL(8)` shear (`max logit diff = 3.45e-13`) drops Linear CKA from `1.0000` to `0.6354` and Procrustes `R²` to `0.3239`, while `GL(8)` `R²` remains `1.000000`—confirming empirically that CKA and Procrustes measure `O(d)` coordinate geometry rather than pure `GL(d)` functional invariance. Dual-nullspace-projected steering (`v ∈ ker(C_shape) ∩ ker(C_size)`) achieves `100%` target flip (`color 0 → 1`) with exact machine-zero off-target logit-difference side effect (`1.94e-15` original, `8.08e-13` sheared), versus `0.5024` off-target shift for naive difference steering and `0.006 / 0.000` flip with severe off-target accuracy collapse (`0.450 / 0.250`) for norm-matched random directions. [Literature review](../literature-review.md) · [PK1 record](01-coordinate-invariance.md) · [Executable experiment](02-empirical-geometry.py)

## Experimental summary

### 2A. Cross-seed alignment (45 pairs across 10 seeds)

| Metric | Mean ± Std | Symmetry group |
| --- | ---: | --- |
| Raw cosine (unaligned) | `−0.0088 ± 0.0936` | Identity only |
| Orthogonal Procrustes `R²` | `+0.6872 ± 0.0985` | `O(8)` |
| Linear CKA | `+0.7475 ± 0.0725` | `O(8)` + isotropic scale |
| `GL(8)` linear regression `R²` | `+0.8024 ± 0.0450` | Full `GL(8)` |

### 2B. Behavior-preserving `GL(8)` shear control (seed 0 vs. sheared seed 0)

| Measurement | Value | Interpretation |
| --- | ---: | --- |
| Max logit change across all `64 × 12` outputs | `3.45e-13` | Identical input–output function |
| Linear CKA | `0.6354` | Degrades sharply under `GL(8)` shear |
| Orthogonal Procrustes `R²` | `0.3239` | Degrades sharply under `GL(8)` shear |
| `GL(8)` linear regression `R²` | `1.000000` | Exact `GL(8)` invariant |
| Relative Euclidean parallelogram residual (before / after) | `0.2053 / 0.2229` | Exact parallelogram equality is `GL(8)`-invariant, but Euclidean Frobenius residual is `O(8)`-dependent |

### 2C. Causal steering (`color 0 → 1`, seed 0)

| Intervention | Target flip (orig / sheared) | Off-target logit-diff shift (orig / sheared) | Min off-target acc (orig / sheared) |
| --- | ---: | ---: | ---: |
| Naive mean-difference vector | `1.000 / 1.000` | `0.5024 / 0.5024` | `1.000 / 1.000` |
| Dual-nullspace causal vector | `1.000 / 1.000` | `1.94e-15 / 8.08e-13` | `1.000 / 1.000` |
| Random direction (20 norm-matched) | `0.006 / 0.000` | `7.6466 / 2182.0321` (max logit) | `0.450 / 0.250` |

## Scope

Causal steering establishes controlled functional effects inside the trained model under tested perturbations; it does not by itself establish external semantic reference or intrinsic understanding.

## Reproduction

```sh
python3 research/structural-foundations-of-artificial-cognition/platos-key/experiments/02-empirical-geometry.py
```
