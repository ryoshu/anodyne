# Anodyne · Structural Foundations of Cognition and Agency

Lean 4.37.0 proofs and empirical Python experiments investigating what must remain structurally true for representations, inferences, agents, and normative rules to preserve the properties attributed to them—and which transformations destroy those properties.

## Repository layout

- **`public/`** — Static HTML summaries with native MathML and no JavaScript or external CDN dependencies. Open [`public/index.html`](public/index.html) when browsing a checkout.
- **`src/`** — Reproducible Lean proofs, Python enumerations/simulations, literature reviews, and experiment records organized by research thread ([`src/README.md`](src/README.md), [`src/structural_foundations_research_map.md`](src/structural_foundations_research_map.md)).
- **`scripts/verify-all.sh`** — Single-command verification script for the Lean libraries, standalone Lean proofs, and the original Python experiments.

The five imported continual editing studies have independent Python environments and reproduction instructions in [src/README.md](src/README.md). Their portfolio summaries appear under Part 3 of the site.

## Deploying the site

```sh
python3 scripts/build-site.py
```

Serve the generated `dist/` directory on any static host. The build includes the summaries, experiment sources, and replication instructions in their repository paths so links work on the deployed site. The imported result records increase the deployment size by roughly 225 MB. For subsequent builds, use a fresh output directory, for example `python3 scripts/build-site.py /tmp/anodyne-site`.

## Replicating the experiments

### Prerequisites
- **Lean 4.37.0** (pinned in [`lean-toolchain`](lean-toolchain); no Mathlib required for any file except `K2SpectralRadius.lean`).
- **Python 3.10+** with `numpy` and `scipy` (used by `platos-key`, `holonomy-state-persistence`, and `grounded-agent-architecture`; all other Python scripts use the standard library only).

### Run everything

```sh
./scripts/verify-all.sh
```

To verify the Mathlib-backed spectral proof `src/korsgaard-constitutivism/experiments/K2SpectralRadius.lean` (checked against Mathlib `v4.37.0`), follow the isolated checkout command at the bottom of [`src/korsgaard-constitutivism/experiments/02-prior-policy-approval.md`](src/korsgaard-constitutivism/experiments/02-prior-policy-approval.md).
