#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Use pinned local toolchain if present
if [ -d "$ROOT/.toolchains/lean-4.37.0-darwin_aarch64/bin" ]; then
  export PATH="$ROOT/.toolchains/lean-4.37.0-darwin_aarch64/bin:$PATH"
fi

echo "==> Building Lake libraries (Searle, Kant)"
lake build Searle Kant

echo "==> Running Lake axiom audits"
lake env lean src/searle-chinese-room/Audit.lean
lake env lean src/kant-categorical-imperative/Audit.lean

echo "==> Checking standalone Lean 4.37.0 proofs"
STANDALONE_LEAN=(
  src/agrippa-justification/experiments/A1Derivation.lean
  src/kant-transcendental/experiments/A3ProofTransfer.lean
  src/kant-transcendental/experiments/KTA1FiniteEvidence.lean
  src/kant-transcendental/experiments/KTA2Composition.lean
  src/kant-transcendental/experiments/KTA3Causality.lean
  src/kant-transcendental/experiments/KTA4Necessity.lean
  src/nietzsche-value-revision/experiments/N1ValueRevision.lean
  src/korsgaard-constitutivism/experiments/K1ReflectiveAgency.lean
  src/korsgaard-constitutivism/experiments/K2PriorPolicyApproval.lean
  src/korsgaard-constitutivism/experiments/K2MultipleParticipants.lean
  src/parfit-personal-identity/experiments/P1BranchingIdentity.lean
  src/parfit-personal-identity/experiments/P2BranchingPrudence.lean
  src/parfit-personal-identity/experiments/P3KernelExistence.lean
  src/quine-putnam-identifiability/experiments/QP1AnchorIdentifiability.lean
  src/quine-putnam-identifiability/experiments/QP2MultiWorldRigidity.lean
  src/quine-putnam-identifiability/experiments/QP3ClassEligibility.lean
  src/wittgenstein-rule-following/experiments/W1RuleIdentifiability.lean
  src/wittgenstein-rule-following/experiments/W2FiniteStateRules.lean
  src/hume-induction/experiments/H1NoFreeLunch.lean
  src/hume-induction/experiments/H2ExchangeableInduction.lean
  src/platos-key/experiments/PK1CoordinateInvariance.lean
  src/holonomy-state-persistence/experiments/HS1DiscreteHolonomy.lean
  src/grounded-agent-architecture/experiments/GA1VerificationKernel.lean
)

for f in "${STANDALONE_LEAN[@]}"; do
  echo "  lean $f"
  lake env lean "$f"
done

echo "==> Running Python enumerations and empirical experiments"
PYTHON_SCRIPTS=(
  src/kant-transcendental/experiments/01-finite-evidence.py
  src/nietzsche-value-revision/experiments/01-value-revision.py
  src/korsgaard-constitutivism/experiments/01-reflective-agency.py
  src/parfit-personal-identity/experiments/01-branching-identity.py
  src/parfit-personal-identity/experiments/02-branching-prudence.py
  src/parfit-personal-identity/experiments/03-kernel-existence.py
  src/quine-putnam-identifiability/experiments/01-anchor-identifiability.py
  src/platos-key/experiments/02-empirical-geometry.py
  src/holonomy-state-persistence/experiments/02-holonomy-simulation.py
  src/grounded-agent-architecture/experiments/02-grounded-agent-eval.py
)

for s in "${PYTHON_SCRIPTS[@]}"; do
  echo "  python3 $s"
  python3 "$s"
done

echo "==> All Lean proofs and Python experiments passed!"
