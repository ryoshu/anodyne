import Kant.KroyUniformWitness

namespace Kant.KroyModelSet.ModelSystem

variable {W : Type} (S : ModelSystem W)

def UnaryHomogeneous : Prop :=
  ∀ w v, S.alternative w v → ∀ p : Formula 1, (∀ a, ¬ p.mentions a) →
    ∀ a b, S.member v (p.instanceAt a) → ¬ S.member v (.neg (p.instanceAt b))

private theorem existential_of_instance (rules : S.Conditions) (decides : S.AlternativesDecide)
    {w v : W} (access : S.alternative w v) (p : Formula 1) (a : Name)
    (holds : S.member v (p.instanceAt a)) : S.member v (.ex p) := by
  apply (decides w v access (.ex p)).resolve_right
  intro denied
  exact rules.consistent v _ holds
    (rules.universalInstance v p.neg a (rules.negExistential v p denied))

private theorem no_unbounded_failures (symmetric : S.I2) {w v : W}
    (uniform : S.UniformWitness w) (access : S.alternative w v) (p : Formula 1)
    (nameFree : ∀ a, ¬ p.mentions a) (existsHere : S.member v (.ex p)) :
    ¬ ∀ cutoff : Nat, ∃ b ≥ cutoff, ¬ S.member v (p.instanceAt b) := by
  intro unbounded
  obtain ⟨names, witnesses⟩ := uniform p
  have clear (list : List Name) :
      ∃ u, S.alternative w u ∧ S.member u (.ex p) ∧
        (∀ cutoff : Nat, ∃ b ≥ cutoff, ¬ S.member u (p.instanceAt b)) ∧
        ∀ a ∈ list, ¬ S.member u (p.instanceAt a) := by
    induction list with
    | nil => exact ⟨v, access, existsHere, unbounded, fun _ h => (List.not_mem_nil h).elim⟩
    | cons a rest ih =>
      obtain ⟨u, edge, e, misses, cleared⟩ := ih
      let bound := Nat.max a (rest.foldr Nat.max 0) + 1
      obtain ⟨b, high, failure⟩ := misses bound
      let f := Formula.swapNames a b
      have inv := Formula.swapNames_involutive a b
      have inj : Function.Injective f := fun {_ _} eq =>
        (inv _).symm.trans ((congrArg f eq).trans (inv _))
      obtain ⟨target, across, image⟩ :=
        symmetric w u edge f inj (fun x => ⟨f x, inv x⟩)
      have same : p.rename f = p := by
        have h := p.rename_congr f id (fun n h => (nameFree n h).elim)
        simpa only [Formula.rename_id] using h
      have eFixed : (Formula.ex p).rename f = .ex p := by
        -- No names occur in the existential either.
        have h := (Formula.ex p).rename_congr f id (fun n h => (nameFree n h).elim)
        simpa only [Formula.rename_id] using h
      have atTarget (n : Name) : S.member target (p.instanceAt n) ↔ S.member u (p.instanceAt (f n)) := by
        have step (k : Name) : (p.instanceAt k).rename f = p.instanceAt (f k) :=
          (p.rename_instanceAt f k).trans (congrArg (fun q => q.instanceAt (f k)) same)
        constructor
        · intro member
          obtain ⟨q, hq, h⟩ := (image _).mp member
          have pulled := congrArg (fun r => r.rename f) h
          rw [q.rename_inverse f f inv, step n] at pulled
          exact pulled ▸ hq
        · intro member
          exact (image _).mpr ⟨_, member, (step (f n)).trans (congrArg p.instanceAt (inv n))⟩
      have aLt : a < b := Nat.lt_of_lt_of_le (Nat.lt_succ_of_le (Nat.le_max_left _ _)) high
      have restLt (n : Name) (h : n ∈ rest) : n < b := by
        have foldBound : ∀ (xs : List Name), n ∈ xs → n ≤ xs.foldr Nat.max 0 := by
          intro xs
          induction xs with
          | nil => intro empty; exact (List.not_mem_nil empty).elim
          | cons x xs step =>
            intro member
            rcases List.mem_cons.mp member with rfl | tail
            · exact Nat.le_max_left _ _
            · exact Nat.le_trans (step tail) (Nat.le_max_right _ _)
        exact Nat.lt_of_lt_of_le
          (Nat.lt_succ_of_le (Nat.le_trans (foldBound rest h) (Nat.le_max_right _ _))) high
      refine ⟨target, across, (image _).mpr ⟨_, e, eFixed⟩, ?_, ?_⟩
      · intro cutoff
        obtain ⟨n, large, absent⟩ := misses (max cutoff (b + 1))
        have bn := Nat.lt_of_lt_of_le (Nat.lt_succ_self b) (Nat.le_trans (Nat.le_max_right _ _) large)
        have fixed : f n = n := by
          simp [f, Formula.swapNames, Nat.ne_of_gt (Nat.lt_trans aLt bn), Nat.ne_of_gt bn]
        exact ⟨n, Nat.le_trans (Nat.le_max_left _ _) large, fun member =>
          absent (fixed ▸ (atTarget n).mp member)⟩
      · intro n h member
        rcases List.mem_cons.mp h with rfl | tail
        · have moved : f n = b := by simp [f, Formula.swapNames]
          exact failure (moved ▸ (atTarget n).mp member)
        · by_cases eq : n = a
          · subst n
            have moved : f a = b := by simp [f, Formula.swapNames]
            exact failure (moved ▸ (atTarget a).mp member)
          · have fixed : f n = n := by simp [f, Formula.swapNames, eq, Nat.ne_of_lt (restLt n tail)]
            exact cleared n tail (fixed ▸ (atTarget n).mp member)
  obtain ⟨u, edge, e, _, cleared⟩ := clear names
  obtain ⟨a, selected, member⟩ := witnesses u edge e
  exact cleared a selected member

theorem uniformWitness_symmetry_implies_unaryHomogeneous (rules : S.Conditions)
    (decides : S.AlternativesDecide) (symmetric : S.I2) (uniform : ∀ w, S.UniformWitness w) :
    S.UnaryHomogeneous := by
  classical
  intro w v access p free a b positive negative
  have e := S.existential_of_instance rules decides access p a positive
  have en := S.existential_of_instance rules decides access p.neg b negative
  have bounded := S.no_unbounded_failures symmetric (uniform w) access p free e
  have allAbove : ∃ k : Nat, ∀ n ≥ k, S.member v (p.instanceAt n) := by
    apply Classical.byContradiction
    intro noBound
    apply bounded
    intro k
    apply Classical.byContradiction
    intro none
    exact noBound ⟨k, fun n above => Classical.byContradiction fun no => none ⟨n, above, no⟩⟩
  obtain ⟨k, all⟩ := allAbove
  apply S.no_unbounded_failures symmetric (uniform w) access p.neg free en
  intro cutoff
  let n := max cutoff k
  exact ⟨n, Nat.le_max_left _ _, rules.consistent v _ (all n (Nat.le_max_right _ _))⟩

theorem jointCompact_symmetry_implies_unaryHomogeneous (rules : S.Conditions)
    (decides : S.AlternativesDecide) (symmetric : S.I2) (compact : S.JointlyCompact) :
    S.UnaryHomogeneous :=
  S.uniformWitness_symmetry_implies_unaryHomogeneous rules decides symmetric
    (S.jointCompact_implies_uniformWitness rules compact decides)

end Kant.KroyModelSet.ModelSystem
