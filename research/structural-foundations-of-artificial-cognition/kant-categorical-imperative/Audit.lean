import Kant

#print axioms Kant.Kroy.permissionTransport_iff_closure
#print axioms Kant.Kroy.closedUnderBijections
#print axioms Kant.Kroy.permittedBeforeSubstitution
#print axioms Kant.Kroy.swapAndSubstitutionDisagree
#print axioms Kant.Kroy.arbitrarySubstitutionBreaksClosure
#print axioms Kant.Kroy.swapSupportsOneNameGeneralization
#print axioms Kant.KroyModelSet.singleton_conditions
#print axioms Kant.KroyModelSet.singleton_I2
#print axioms Kant.KroyModelSet.singleton_not_I1
#print axioms Kant.KroyModelSet.binary_counterexample
#print axioms Kant.KroyModelSet.modelSetCounterexample
#print axioms Kant.KroyModelSet.Formula.rename_swap_eq_replace
#print axioms Kant.KroyModelSet.ModelSystem.I2_implies_freshPossible
#print axioms Kant.KroyModelSet.ModelSystem.I2_implies_freshI1_of_decidesPermissions
#print axioms Kant.KroyModelSet.Freshness.freshTransport_does_not_imply_I2
#print axioms Kant.KroyModelSet.Freshness.I2_does_not_imply_membership_freshI1
#print axioms Kant.KroyModelSet.ModelSystem.jointTransport_implies_freshJoint
#print axioms Kant.KroyModelSet.ModelSystem.freshJoint_transports_renaming
#print axioms Kant.KroyModelSet.ModelSystem.freshJoint_iff_jointTransport
#print axioms Kant.KroyModelSet.ModelSystem.I2_iff_finitePatternTransport
#print axioms Kant.KroyModelSet.ModelSystem.I2_iff_jointTransport_of_compact_deciding
#print axioms Kant.KroyModelSet.ModelSystem.I2_iff_freshJoint_of_compact_deciding
#print axioms Kant.KroyModelSet.ModelSystem.I2_iff_freshJoint_of_patternClosed_deciding
#print axioms Kant.KroyModelSet.ModelSystem.freshPossible_implies_freshJoint_of_deciding
#print axioms Kant.KroyModelSet.ModelSystem.I2_iff_freshPossible_of_compact_deciding
#print axioms Kant.KroyModelSet.ModelSystem.I2_iff_freshPossible_of_patternClosed_deciding
#print axioms Kant.KroyModelSet.ModelSystem.I2_iff_freshI1_of_compact_deciding
#print axioms Kant.KroyModelSet.Freshness.finite_patterns_do_not_imply_I2
#print axioms Kant.KroyModelSet.CompleteAlternatives.system_conditions
#print axioms Kant.KroyModelSet.CompleteAlternatives.complete_alternatives_counterexample
#print axioms Kant.Refusal.willing_iff_everyCoveredRole
#print axioms Kant.Refusal.projectUsesParticipation
#print axioms Kant.Refusal.actualRefusalLoss
#print axioms Kant.Refusal.universalizationKeepsLoss_iff
#print axioms Kant.Refusal.incompatible_iff
#print axioms Kant.Refusal.incompatible_iff_persistentCoveredProtected
#print axioms Kant.Refusal.refusalLossObstructsUnderConditions
#print axioms Kant.Refusal.repairAllowsWillingDespiteActualLoss
#print axioms Kant.Refusal.organizerOnlyAllowsWillingDespitePersistentLoss
#print axioms Kant.Refusal.weakCommitmentAllowsWillingDespitePersistentLoss

open Kant.Refusal

#eval [(Institution.exclusive), .reciprocal].flatMap fun institution =>
  [(Scope.organizerOnly), .allAffected].flatMap fun scope =>
    [(Commitment.attainableAccess), .accessWhenDeclining].map fun commitment =>
      (institution, scope, commitment, canWill institution scope commitment)
