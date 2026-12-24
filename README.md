# Anodyne · Structural Foundations of Cognition and Agency

Lean 4.37.0 proofs and empirical Python experiments investigating what must remain structurally true for representations, inferences, agents, and normative rules to preserve the properties attributed to them—and which transformations destroy those properties.

## Core research question

> What is the minimal structure necessary for coherent cognition?
>
> **Corollary:** Which properties of cognition are intrinsic to the reasoning substrate, and which emerge only through its relationship with an external world?

Sparked by Andrej Karpathy's comments on a *Cognitive Core*. See [`src/structural_foundations_research_map.md`](src/structural_foundations_research_map.md) for how the individual threads relate to this framing, and [`src/cognitive-core-criteria.md`](src/cognitive-core-criteria.md) for the falsifiable criteria for success.

## Repository layout

- **`public/`** — Static HTML site for `anodynelabs.org` (zero JavaScript, zero external CDN dependencies, native MathML). Start at [`public/index.html`](public/index.html) or the research portfolio at [`public/research/index.html`](public/research/index.html).
- **`src/`** — Reproducible Lean proofs, Python enumerations/simulations, literature reviews, and experiment records organized by research thread ([`src/README.md`](src/README.md), [`src/structural_foundations_research_map.md`](src/structural_foundations_research_map.md)).
- **`scripts/verify-all.sh`** — Single-command verification script for the Lean libraries, standalone Lean proofs, and the original Python experiments.

The five imported continual editing studies have independent Python environments and reproduction instructions in [src/README.md](src/README.md), and the unified Apple Silicon MLX continual-memory + `gia-core` runtime lives in [`src/mlx-doctor-sleep/README.md`](src/mlx-doctor-sleep/README.md). Their portfolio summaries appear under Part 3 of the research index.

## Deploying the site

```sh
python3 scripts/build-site.py --force
```

Serve the generated `dist/` directory at the webroot of `anodynelabs.org` (`dist/index.html` → `/`, `dist/research/index.html` → `/research/`, `dist/src/...` → `/src/...`). The build flattens `public/` to the webroot and adjusts relative links to `src/` and `README.md` so every summary, source file, and replication record resolves cleanly on the deployed site. The imported result records increase the deployment size by roughly 225 MB. To write to a separate directory without replacing `dist/`, pass a path such as `python3 scripts/build-site.py /tmp/anodyne-site`.

## Replicating the experiments

### Prerequisites
- **Lean 4.37.0** (pinned in [`lean-toolchain`](lean-toolchain); no Mathlib required for any file except `K2SpectralRadius.lean`).
- **Python 3.10+** with `numpy` and `scipy` (used by `platos-key`, `holonomy-state-persistence`, and `grounded-agent-architecture`; all other Python scripts use the standard library only).

### Run everything

```sh
./scripts/verify-all.sh
```

To verify the Mathlib-backed spectral proof `src/korsgaard-constitutivism/experiments/K2SpectralRadius.lean` (checked against Mathlib `v4.37.0`), follow the isolated checkout command at the bottom of [`src/korsgaard-constitutivism/experiments/02-prior-policy-approval.md`](src/korsgaard-constitutivism/experiments/02-prior-policy-approval.md).
