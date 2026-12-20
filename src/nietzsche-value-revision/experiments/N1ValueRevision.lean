namespace Nietzsche.N1

inductive Priority where
  | a
  | b
  deriving DecidableEq

/-- Attribute levels are 0 through 3, with ties excluded from the menu. -/
structure Option where
  a : Fin 4
  b : Fin 4
  unequal : a ≠ b

def focus (x : Option) : Priority :=
  if x.a < x.b then .a else .b

def score (priority : Priority) (x : Option) : Nat :=
  match priority with
  | .a => 2 * x.a.val + x.b.val
  | .b => x.a.val + 2 * x.b.val

section Paths

variable {State Rubric : Type}
variable (priority : State → Rubric) (evaluate : Rubric → State → Nat)

def improves (rubric : Rubric) (x y : State) : Prop :=
  evaluate rubric x < evaluate rubric y

def switchesAndReturns (x y z : State) : Prop :=
  priority x ≠ priority y ∧ priority x = priority z

def updatedPriority (x y z : State) : Prop :=
  improves evaluate (priority x) x y ∧ improves evaluate (priority y) y z

def fixedPriority (x y z : State) : Prop :=
  improves evaluate (priority x) x y ∧ improves evaluate (priority x) y z

def bothPriorities (x y z : State) : Prop :=
  updatedPriority priority evaluate x y z ∧
    improves evaluate (priority y) x y ∧ improves evaluate (priority z) y z

def reversal (x z : State) : Prop :=
  improves evaluate (priority x) z x

theorem fixedPriority_noReversal {x y z : State}
    (accepted : fixedPriority priority evaluate x y z) :
    ¬ reversal priority evaluate x z :=
  Nat.lt_asymm (Nat.lt_trans accepted.1 accepted.2)

theorem bothPriorities_noReversal {x y z : State}
    (returns : priority x = priority z)
    (accepted : bothPriorities priority evaluate x y z) :
    ¬ reversal priority evaluate x z := by
  have second : improves evaluate (priority x) y z := returns ▸ accepted.2.2
  exact Nat.lt_asymm (Nat.lt_trans accepted.1.1 second)

def bothPriorityStep (x y : State) : Prop :=
  improves evaluate (priority x) x y ∧ improves evaluate (priority y) x y

theorem bothPriorities_iff_steps (x y z : State) :
    bothPriorities priority evaluate x y z ↔
      bothPriorityStep priority evaluate x y ∧ bothPriorityStep priority evaluate y z := by
  constructor
  · rintro ⟨⟨first, second⟩, firstAdopted, secondAdopted⟩
    exact ⟨⟨first, firstAdopted⟩, ⟨second, secondAdopted⟩⟩
  · rintro ⟨⟨first, firstAdopted⟩, ⟨second, secondAdopted⟩⟩
    exact ⟨⟨first, second⟩, firstAdopted, secondAdopted⟩

inductive BothPriorityPath : Nat → State → State → Prop where
  | nil (x : State) : BothPriorityPath 0 x x
  | cons {n : Nat} {x y z : State} :
      bothPriorityStep priority evaluate x y →
      BothPriorityPath n y z → BothPriorityPath (n + 1) x z

/-- The score under the current priority rises on each step when that priority minimizes the score. -/
theorem currentScore_lt_of_step
    (minimizes : ∀ x rubric, evaluate (priority x) x ≤ evaluate rubric x)
    {x y : State} (step : bothPriorityStep priority evaluate x y) :
    evaluate (priority x) x < evaluate (priority y) y :=
  Nat.lt_of_le_of_lt (minimizes x (priority y)) step.2

theorem currentScore_le_along_path
    (minimizes : ∀ x rubric, evaluate (priority x) x ≤ evaluate rubric x)
    {n : Nat} {x z : State} (path : BothPriorityPath priority evaluate n x z) :
    evaluate (priority x) x ≤ evaluate (priority z) z := by
  induction path with
  | nil => exact Nat.le_refl _
  | cons step _ ih =>
    exact Nat.le_trans (Nat.le_of_lt (currentScore_lt_of_step priority evaluate minimizes step)) ih

theorem currentScore_lt_along_nonempty_path
    (minimizes : ∀ x rubric, evaluate (priority x) x ≤ evaluate rubric x)
    {n : Nat} {x z : State} (path : BothPriorityPath priority evaluate (n + 1) x z) :
    evaluate (priority x) x < evaluate (priority z) z := by
  cases path with
  | cons step tail =>
    exact Nat.lt_of_lt_of_le (currentScore_lt_of_step priority evaluate minimizes step)
      (currentScore_le_along_path priority evaluate minimizes tail)

theorem returningPath_noReversal
    (minimizes : ∀ x rubric, evaluate (priority x) x ≤ evaluate rubric x)
    {n : Nat} {x z : State} (path : BothPriorityPath priority evaluate n x z)
    (returns : priority x = priority z) : ¬ reversal priority evaluate x z := by
  have monotone := currentScore_le_along_path priority evaluate minimizes path
  rw [← returns] at monotone
  exact Nat.not_lt_of_ge monotone

/-- The first and last steps use the starting priority, so any reversal needs a middle step. -/
theorem returningReversal_requires_three_steps {n : Nat} {x z : State}
    (path : BothPriorityPath priority evaluate n x z)
    (returns : priority x = priority z) (reverses : reversal priority evaluate x z) :
    3 ≤ n := by
  cases path with
  | nil => exact (Nat.lt_irrefl _ reverses).elim
  | cons first tail =>
    cases tail with
    | nil => exact (Nat.lt_asymm first.1 reverses).elim
    | cons second rest =>
      cases rest with
      | nil =>
        have accepted := (bothPriorities_iff_steps priority evaluate _ _ _).mpr ⟨first, second⟩
        exact (bothPriorities_noReversal priority evaluate returns accepted reverses).elim
      | cons => exact Nat.succ_le_succ (Nat.succ_le_succ (Nat.succ_le_succ (Nat.zero_le _)))

end Paths

private theorem score_weights_le {a b : Nat} (ordered : a ≤ b) : 2 * a + b ≤ a + 2 * b := by
  rw [Nat.two_mul, Nat.two_mul]
  calc
    a + a + b = (a + b) + a := Nat.add_right_comm a a b
    _ ≤ (a + b) + b := Nat.add_le_add_left ordered _
    _ = a + (b + b) := Nat.add_assoc _ _ _

theorem focus_minimizes_score (x : Option) (rubric : Priority) :
    score (focus x) x ≤ score rubric x := by
  unfold focus
  by_cases aLower : x.a < x.b
  · rw [ite_eq_left aLower]
    cases rubric with
    | a => exact Nat.le_refl _
    | b => exact score_weights_le (Nat.le_of_lt aLower)
  · rw [ite_eq_right aLower]
    cases rubric with
    | a =>
      have bLower : x.b.val ≤ x.a.val := Nat.le_of_not_gt aLower
      change x.a.val + 2 * x.b.val ≤ 2 * x.a.val + x.b.val
      rw [Nat.add_comm x.a.val, Nat.add_comm (2 * x.a.val)]
      exact score_weights_le bLower
    | b => exact Nat.le_refl _

theorem bothPriorityReturningPath_noReversal {n : Nat} {x z : Option}
    (path : BothPriorityPath focus score n x z) (returns : focus x = focus z) :
    ¬ reversal focus score x z :=
  returningPath_noReversal focus score focus_minimizes_score path returns

def reversalStart : Option := ⟨0, 3, by decide⟩
def reversalMiddle : Option := ⟨2, 0, by decide⟩
def reversalEnd : Option := ⟨0, 2, by decide⟩

theorem concreteReversal :
    switchesAndReturns focus reversalStart reversalMiddle reversalEnd ∧
      updatedPriority focus score reversalStart reversalMiddle reversalEnd ∧
      reversal focus score reversalStart reversalEnd := by
  unfold switchesAndReturns updatedPriority reversal improves
  decide

theorem concreteReversalScores :
    score .a reversalStart = 3 ∧ score .a reversalMiddle = 4 ∧
      score .b reversalMiddle = 2 ∧ score .b reversalEnd = 4 ∧
      score .a reversalEnd = 2 := by
  decide

theorem fixedPriority_acceptsReturningPath :
    ∃ x y z : Option, switchesAndReturns focus x y z ∧ fixedPriority focus score x y z := by
  refine ⟨⟨0, 1, by decide⟩, ⟨1, 0, by decide⟩, ⟨0, 3, by decide⟩, ?_⟩
  unfold switchesAndReturns fixedPriority improves
  decide

theorem bothPriorities_acceptsReturningPath :
    ∃ x y z : Option, switchesAndReturns focus x y z ∧ bothPriorities focus score x y z := by
  refine ⟨⟨0, 1, by decide⟩, ⟨2, 1, by decide⟩, ⟨2, 3, by decide⟩, ?_⟩
  unfold switchesAndReturns bothPriorities updatedPriority improves
  decide

theorem bothPriorities_acceptsThreeStepReturningPath :
    ∃ x y z : Option, focus x ≠ focus y ∧ focus x = focus z ∧
      BothPriorityPath focus score 3 x z := by
  let x : Option := ⟨0, 1, by decide⟩
  let y : Option := ⟨3, 0, by decide⟩
  let u : Option := ⟨2, 1, by decide⟩
  let z : Option := ⟨2, 3, by decide⟩
  refine ⟨x, y, z, by decide, by decide, .cons (y := y) ?_ (.cons (y := u) ?_ (.cons ?_ (.nil z)))⟩
  all_goals unfold bothPriorityStep improves; decide

/-- Change focus only at `(2, 0)` and `(0, 2)`, treating the attributes symmetrically. -/
def focusFlippedAtTotalTwo (x : Option) : Priority :=
  if x.a.val + x.b.val = 2 then
    match focus x with
    | .a => .b
    | .b => .a
  else focus x

theorem threeStepReturningReversal :
    ∃ x y z w : Option,
      focusFlippedAtTotalTwo x = .a ∧ focusFlippedAtTotalTwo y = .b ∧
      focusFlippedAtTotalTwo z = .b ∧ focusFlippedAtTotalTwo w = .a ∧
      BothPriorityPath focusFlippedAtTotalTwo score 3 x w ∧
      reversal focusFlippedAtTotalTwo score x w := by
  let x : Option := ⟨2, 0, by decide⟩
  let y : Option := ⟨3, 0, by decide⟩
  let z : Option := ⟨0, 2, by decide⟩
  let w : Option := ⟨0, 3, by decide⟩
  refine ⟨x, y, z, w, by decide, by decide, by decide, by decide,
    .cons (y := y) ?_ (.cons (y := z) ?_ (.cons ?_ (.nil w))), ?_⟩
  all_goals
    first | unfold bothPriorityStep | unfold reversal
    unfold improves
    decide

/-- Minimum-score focus is sufficient, but a constant priority also rules out reversals. -/
theorem constantPriority_path_noReversal {rubric : Priority} {n : Nat} {x z : Option}
    (path : BothPriorityPath (fun _ : Option => rubric) score n x z) :
    ¬ reversal (fun _ : Option => rubric) score x z := by
  have monotone : score rubric x ≤ score rubric z := by
    induction path with
    | nil => exact Nat.le_refl _
    | cons step _ ih => exact Nat.le_trans (Nat.le_of_lt step.1) ih
  exact Nat.not_lt_of_ge monotone

section SafeRules

variable {State : Type} (rule : State → Priority) (evaluate : Priority → State → Nat)

/-- No path that returns to its starting priority ends below its starting score. -/
def ReturningSafe : Prop :=
  ∀ {n x z}, BothPriorityPath rule evaluate n x z → rule x = rule z →
    ¬ reversal rule evaluate x z

private theorem threeStepPath_steps {x w : State}
    (path : BothPriorityPath rule evaluate 3 x w) :
    ∃ y z, bothPriorityStep rule evaluate x y ∧
      bothPriorityStep rule evaluate y z ∧ bothPriorityStep rule evaluate z w := by
  cases path with
  | cons first rest =>
    cases rest with
    | cons second rest =>
      cases rest with
      | cons third rest =>
        cases rest with
        | nil => exact ⟨_, _, first, second, third⟩

private theorem same_other_priority {home left right : Priority} (hb : left ≠ home) (hc : right ≠ home) : left = right := by
  cases home <;> cases left <;> cases right <;> first | rfl | contradiction

/-- With two priorities, an excursion can be compressed to one step at the other priority. -/
theorem returningSafe_of_noThree
    (noThree : ∀ {x z}, BothPriorityPath rule evaluate 3 x z → rule x = rule z →
      ¬ reversal rule evaluate x z) : ReturningSafe rule evaluate := by
  intro n start finish path returns
  let carried (atState : State) : Prop :=
    (rule atState = rule start ∧ evaluate (rule start) start ≤ evaluate (rule start) atState) ∨
      (rule atState ≠ rule start ∧ ∃ last first,
        rule last = rule start ∧
        evaluate (rule start) start ≤ evaluate (rule start) last ∧
        bothPriorityStep rule evaluate last first ∧ rule first = rule atState ∧
        (first = atState ∨ improves evaluate (rule atState) first atState))
  have advance {x z : State} (seen : carried x)
      (edge : bothPriorityStep rule evaluate x z) : carried z := by
    rcases seen with ⟨atStart, bound⟩ | ⟨away, last, first, lastHome, bound, out, firstRule, inside⟩
    · by_cases comesHome : rule z = rule start
      · exact Or.inl ⟨comesHome, Nat.le_trans bound
          (Nat.le_of_lt (atStart ▸ edge.1))⟩
      · exact Or.inr ⟨comesHome, x, z, atStart, bound, edge, rfl, Or.inl rfl⟩
    · by_cases comesHome : rule z = rule start
      · have clears : evaluate (rule start) last ≤ evaluate (rule start) z := by
          rcases inside with rfl | middle
          · have firstGain : improves evaluate (rule start) last first := lastHome ▸ out.1
            have lastGain : improves evaluate (rule start) first z := comesHome ▸ edge.2
            exact Nat.le_of_lt (Nat.lt_trans firstGain lastGain)
          · have middleStep : bothPriorityStep rule evaluate first x :=
              ⟨firstRule.symm ▸ middle, middle⟩
            have excursion : BothPriorityPath rule evaluate 3 last z :=
              .cons out (.cons middleStep (.cons edge (.nil z)))
            have stays := noThree excursion (lastHome.trans comesHome.symm)
            exact lastHome ▸ Nat.le_of_not_gt stays
        exact Or.inl ⟨comesHome, Nat.le_trans bound clears⟩
      · have agrees := same_other_priority away comesHome
        have finalStep : improves evaluate (rule z) x z := edge.2
        have grows : improves evaluate (rule z) first z := by
          rcases inside with rfl | middle
          · exact finalStep
          · exact Nat.lt_trans (agrees ▸ middle) finalStep
        exact Or.inr ⟨comesHome, last, first, lastHome, bound, out,
          firstRule.trans agrees, Or.inr grows⟩
  have along {n x z} (path : BothPriorityPath rule evaluate n x z) :
      carried x → carried z := by
    induction path with
    | nil => exact id
    | cons edge _ ih => exact fun h => ih (advance h edge)
  rcases along path (Or.inl ⟨rfl, Nat.le_refl _⟩) with ⟨_, increasing⟩ | ⟨away, _⟩
  · exact Nat.not_lt_of_ge increasing
  · exact (away returns.symm).elim

end SafeRules

private abbrev Coordinates := Fin 4 × Fin 4

private def coords (x : Option) : Coordinates := (x.a, x.b)

private def scoreA (x : Coordinates) : Nat := 2 * x.1.val + x.2.val

private def scoreB (x : Coordinates) : Nat := x.1.val + 2 * x.2.val

private def geometryA (x y z w : Coordinates) : Prop :=
  scoreA x < scoreA y ∧ scoreB x < scoreB y ∧
  scoreB y < scoreB z ∧
  scoreA z < scoreA w ∧ scoreB z < scoreB w ∧
  scoreA w < scoreA x

private def shapeOne (x y z w : Coordinates) : Prop :=
  x = (2, 0) ∧ y = (3, 0) ∧ z = (0, 2) ∧ w = (0, 3)

private def shapeTwo (x y z w : Coordinates) : Prop :=
  x = (3, 0) ∧ y = (3, 1) ∧ z = (0, 3) ∧ w = (1, 3)


private def checkAllLevels (p : Fin 4 → Bool) : Bool :=
  p 0 && (p 1 && (p 2 && p 3))

private theorem checkAllLevels_sound {p : Fin 4 → Bool}
    (checked : checkAllLevels p = true) (level : Fin 4) : p level = true := by
  have levels : level = 0 ∨ level = 1 ∨ level = 2 ∨ level = 3 := by decide +revert
  simp only [checkAllLevels, Bool.and_eq_true] at checked
  rcases levels with rfl | rfl | rfl | rfl
  · exact checked.1
  · exact checked.2.1
  · exact checked.2.2.1
  · exact checked.2.2.2

private instance (x y z w : Coordinates) : Decidable (geometryA x y z w) := by
  unfold geometryA
  infer_instance

private instance (x y z w : Coordinates) : Decidable (shapeOne x y z w) := by
  unfold shapeOne
  infer_instance

private instance (x y z w : Coordinates) : Decidable (shapeTwo x y z w) := by
  unfold shapeTwo
  infer_instance

private def geometryCheck (xa xb ya yb za zb wa wb : Fin 4) : Bool :=
  decide (xa ≠ xb → ya ≠ yb → za ≠ zb → wa ≠ wb →
    geometryA (xa, xb) (ya, yb) (za, zb) (wa, wb) →
    shapeOne (xa, xb) (ya, yb) (za, zb) (wa, wb) ∨
      shapeTwo (xa, xb) (ya, yb) (za, zb) (wa, wb))

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem geometryCheck_all :
    (checkAllLevels fun xa => checkAllLevels fun xb =>
      checkAllLevels fun ya => checkAllLevels fun yb =>
      checkAllLevels fun za => checkAllLevels fun zb =>
      checkAllLevels fun wa => checkAllLevels fun wb => geometryCheck xa xb ya yb za zb wa wb) =
      true := by decide

private theorem classifyGeometryA (x y z w : Option)
    (geometry : geometryA (coords x) (coords y) (coords z) (coords w)) :
    shapeOne (coords x) (coords y) (coords z) (coords w) ∨
      shapeTwo (coords x) (coords y) (coords z) (coords w) := by
  have h := checkAllLevels_sound
    (checkAllLevels_sound (checkAllLevels_sound (checkAllLevels_sound
      (checkAllLevels_sound (checkAllLevels_sound (checkAllLevels_sound
        geometryCheck_all x.a) x.b) y.a) y.b) z.a) z.b) w.a
  exact of_decide_eq_true (checkAllLevels_sound h w.b) x.unequal y.unequal z.unequal w.unequal geometry

def Priority.other : Priority → Priority
  | .a => .b
  | .b => .a

/-- Express a candidate path in the coordinate system of its starting priority. -/
private def orient (r : Priority) (x : Option) : Option :=
  match r with
  | .a => x
  | .b => ⟨x.b, x.a, x.unequal.symm⟩

private theorem scoreA_orient (r : Priority) (x : Option) :
    scoreA (coords (orient r x)) = score r x := by
  cases r <;> simp [scoreA, coords, orient, score, Nat.add_comm]

private theorem scoreB_orient (r : Priority) (x : Option) :
    scoreB (coords (orient r x)) = score r.other x := by
  cases r <;> simp [scoreB, coords, orient, score, Priority.other, Nat.add_comm]

private theorem other_of_ne {r r' : Priority} (h : r' ≠ r) : r' = r.other := by
  cases r <;> cases r' <;> first | rfl | contradiction

/-- The two listed shapes use A–B–B–A. Orienting by B admits their coordinate mirrors. -/
def HasForbiddenAssignment (rule : Option → Priority) : Prop :=
  ∃ (r : Priority) (x y z w : Option),
    rule x = r ∧ rule y = r.other ∧ rule z = r.other ∧ rule w = r ∧
    (shapeOne (coords (orient r x)) (coords (orient r y)) (coords (orient r z)) (coords (orient r w)) ∨
      shapeTwo (coords (orient r x)) (coords (orient r y)) (coords (orient r z)) (coords (orient r w)))

private theorem forbidden_of_threeStepReversal (rule : Option → Priority) {x w : Option}
    (path : BothPriorityPath rule score 3 x w) (returns : rule x = rule w)
    (reverses : reversal rule score x w) : HasForbiddenAssignment rule := by
  obtain ⟨y, z, first, second, third⟩ := threeStepPath_steps _ _ path
  have thirdA : improves score (rule x) z w := returns ▸ third.2
  have middle_not_A : ¬ improves score (rule x) y z := fun middle =>
    Nat.lt_asymm (Nat.lt_trans first.1 (Nat.lt_trans middle thirdA)) reverses
  have yOther := other_of_ne (fun h => middle_not_A (h ▸ second.1) : rule y ≠ rule x)
  have zOther := other_of_ne (fun h => middle_not_A (h ▸ second.2) : rule z ≠ rule x)
  let r := rule x
  have geometry : geometryA (coords (orient r x)) (coords (orient r y))
      (coords (orient r z)) (coords (orient r w)) := by
    simp only [geometryA, scoreA_orient, scoreB_orient]
    exact ⟨first.1, yOther ▸ first.2, yOther ▸ second.1, thirdA, zOther ▸ third.1, reverses⟩
  exact ⟨r, x, y, z, w, rfl, yOther, zOther, returns.symm,
    classifyGeometryA _ _ _ _ geometry⟩

private theorem shapes_have_geometry {x y z w : Coordinates}
    (shape : shapeOne x y z w ∨ shapeTwo x y z w) : geometryA x y z w := by
  rcases shape with ⟨rfl, rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl, rfl⟩ <;>
    unfold geometryA <;> decide

theorem forbiddenAssignment_has_threeStepReversal (rule : Option → Priority)
    (forbidden : HasForbiddenAssignment rule) :
    ∃ x w, BothPriorityPath rule score 3 x w ∧ rule x = rule w ∧ reversal rule score x w := by
  obtain ⟨r, x, y, z, w, hx, hy, hz, hw, shape⟩ := forbidden
  have geometry := shapes_have_geometry shape
  simp only [geometryA, scoreA_orient, scoreB_orient] at geometry
  obtain ⟨firstA, firstB, middle, lastA, lastB, reverses⟩ := geometry
  have first : bothPriorityStep rule score x y := ⟨hx.symm ▸ firstA, hy.symm ▸ firstB⟩
  have second : bothPriorityStep rule score y z := ⟨hy.symm ▸ middle, hz.symm ▸ middle⟩
  have third : bothPriorityStep rule score z w := ⟨hz.symm ▸ lastB, hw.symm ▸ lastA⟩
  refine ⟨x, w, .cons first (.cons second (.cons third (.nil w))), hx.trans hw.symm, ?_⟩
  unfold reversal improves
  rwa [hx]

/-- The listed focus assignments are the only obstructions, for paths of any finite length. -/
theorem returningSafe_iff_avoids_forbidden_assignments (rule : Option → Priority) :
    ReturningSafe rule score ↔ ¬ HasForbiddenAssignment rule := by
  constructor
  · intro safe forbidden
    obtain ⟨_, _, path, returns, reverses⟩ := forbiddenAssignment_has_threeStepReversal rule forbidden
    exact safe path returns reverses
  · intro avoids
    apply returningSafe_of_noThree
    intro x w path returns reverses
    exact avoids (forbidden_of_threeStepReversal rule path returns reverses)

private def point (a b : Fin 4) (different : a ≠ b := by decide) : Option :=
  ⟨a, b, different⟩

def firstForbidden (rule : Option → Priority) : Prop :=
  rule (point 2 0) = .a ∧ rule (point 3 0) = .b ∧
    rule (point 0 2) = .b ∧ rule (point 0 3) = .a

def secondForbidden (rule : Option → Priority) : Prop :=
  rule (point 3 0) = .a ∧ rule (point 3 1) = .b ∧
    rule (point 0 3) = .b ∧ rule (point 1 3) = .a

private theorem coords_injective : Function.Injective coords := by
  intro x y h
  cases x
  cases y
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj h
  rfl

private theorem orient_twice (r : Priority) (x : Option) : orient r (orient r x) = x := by
  cases r <;> cases x <;> rfl

private theorem original_of_oriented_coords {r : Priority} {x t : Option}
    (h : coords (orient r x) = coords t) : x = orient r t := by
  have same := congrArg (orient r) (coords_injective h)
  rw [orient_twice] at same
  exact same

theorem hasForbiddenAssignment_iff_two_patterns (rule : Option → Priority) :
    HasForbiddenAssignment rule ↔ firstForbidden rule ∨ secondForbidden rule := by
  constructor
  · rintro ⟨r, x, y, z, w, hx, hy, hz, hw, shape⟩
    rcases shape with ⟨shapeX, shapeY, shapeZ, shapeW⟩ | ⟨shapeX, shapeY, shapeZ, shapeW⟩
    · rw [original_of_oriented_coords (t := point 2 0) shapeX] at hx
      rw [original_of_oriented_coords (t := point 3 0) shapeY] at hy
      rw [original_of_oriented_coords (t := point 0 2) shapeZ] at hz
      rw [original_of_oriented_coords (t := point 0 3) shapeW] at hw
      cases r
      · exact Or.inl ⟨hx, hy, hz, hw⟩
      · exact Or.inl ⟨hz, hw, hx, hy⟩
    · rw [original_of_oriented_coords (t := point 3 0) shapeX] at hx
      rw [original_of_oriented_coords (t := point 3 1) shapeY] at hy
      rw [original_of_oriented_coords (t := point 0 3) shapeZ] at hz
      rw [original_of_oriented_coords (t := point 1 3) shapeW] at hw
      cases r
      · exact Or.inr ⟨hx, hy, hz, hw⟩
      · exact Or.inr ⟨hz, hw, hx, hy⟩
  · rintro (⟨hx, hy, hz, hw⟩ | ⟨hx, hy, hz, hw⟩)
    · exact ⟨.a, point 2 0, point 3 0, point 0 2, point 0 3,
        hx, hy, hz, hw, Or.inl ⟨rfl, rfl, rfl, rfl⟩⟩
    · exact ⟨.a, point 3 0, point 3 1, point 0 3, point 1 3,
        hx, hy, hz, hw, Or.inr ⟨rfl, rfl, rfl, rfl⟩⟩

theorem returningSafe_iff_two_patterns_absent (rule : Option → Priority) :
    ReturningSafe rule score ↔ ¬ firstForbidden rule ∧ ¬ secondForbidden rule := by
  rw [returningSafe_iff_avoids_forbidden_assignments, hasForbiddenAssignment_iff_two_patterns, not_or]

section UniversalMenuSafety

variable {State : Type} (evaluate : Priority → State → Nat)

/-- In increasing B-score order, the four A-score ranks are 3, 4, 1, 2. -/
def CrossedScoreChains : Prop :=
  ∃ x y z w : State,
    evaluate .b x < evaluate .b y ∧ evaluate .b y < evaluate .b z ∧
    evaluate .b z < evaluate .b w ∧
    evaluate .a z < evaluate .a w ∧ evaluate .a w < evaluate .a x ∧
    evaluate .a x < evaluate .a y

private theorem crossedChains_of_threeStepReversal
    (rule : State → Priority) {x w : State}
    (path : BothPriorityPath rule evaluate 3 x w) (returns : rule x = rule w)
    (reverses : reversal rule evaluate x w) : CrossedScoreChains evaluate := by
  obtain ⟨y, z, first, second, third⟩ := threeStepPath_steps _ _ path
  have lastHome : improves evaluate (rule x) z w := returns ▸ third.2
  have middle_not_home : ¬ improves evaluate (rule x) y z := fun middle =>
    Nat.lt_asymm (Nat.lt_trans first.1 (Nat.lt_trans middle lastHome)) reverses
  have yOther := other_of_ne (fun h => middle_not_home (h ▸ second.1) : rule y ≠ rule x)
  have zOther := other_of_ne (fun h => middle_not_home (h ▸ second.2) : rule z ≠ rule x)
  have firstAway : improves evaluate (rule x).other x y := yOther ▸ first.2
  have middleAway : improves evaluate (rule x).other y z := yOther ▸ second.1
  have lastAway : improves evaluate (rule x).other z w := zOther ▸ third.1
  have firstHome := first.1
  unfold reversal improves at reverses
  unfold improves at firstHome lastHome firstAway middleAway lastAway
  cases home : rule x with
  | a =>
    rw [home] at firstHome lastHome reverses firstAway middleAway lastAway
    exact ⟨x, y, z, w, firstAway, middleAway, lastAway, lastHome, reverses, firstHome⟩
  | b =>
    rw [home] at firstHome lastHome reverses firstAway middleAway lastAway
    exact ⟨z, w, x, y, lastHome, reverses, firstHome, firstAway, middleAway, lastAway⟩

theorem crossedChains_admit_returningReversal (crossed : CrossedScoreChains evaluate) :
    ∃ rule : State → Priority, ∃ x w, BothPriorityPath rule evaluate 3 x w ∧
      rule x = rule w ∧ reversal rule evaluate x w := by
  classical
  obtain ⟨x, y, z, w, bxy, byz, bzw, azw, awx, axy⟩ := crossed
  let rule (v : State) : Priority := if v = x ∨ v = w then .a else .b
  have atX : rule x = .a := by simp [rule]
  have atW : rule w = .a := by simp [rule]
  have yNotX : y ≠ x := fun h => (Nat.ne_of_gt bxy) (congrArg (evaluate .b) h)
  have yNotW : y ≠ w := fun h => (Nat.ne_of_lt (Nat.lt_trans byz bzw))
    (congrArg (evaluate .b) h)
  have zNotX : z ≠ x := fun h => (Nat.ne_of_gt (Nat.lt_trans bxy byz))
    (congrArg (evaluate .b) h)
  have zNotW : z ≠ w := fun h => (Nat.ne_of_lt bzw) (congrArg (evaluate .b) h)
  have atY : rule y = .b := by simp [rule, yNotX, yNotW]
  have atZ : rule z = .b := by simp [rule, zNotX, zNotW]
  have first : bothPriorityStep rule evaluate x y := ⟨atX.symm ▸ axy, atY.symm ▸ bxy⟩
  have middle : bothPriorityStep rule evaluate y z := ⟨atY.symm ▸ byz, atZ.symm ▸ byz⟩
  have last : bothPriorityStep rule evaluate z w := ⟨atZ.symm ▸ bzw, atW.symm ▸ azw⟩
  refine ⟨rule, x, w, .cons first (.cons middle (.cons last (.nil w))), atX.trans atW.symm, ?_⟩
  unfold reversal improves
  rwa [atX]

/-- A two-priority menu is safe for every focus rule exactly when it avoids the strict 3412 pattern. -/
theorem allFocusRules_safe_iff_noCrossedChains :
    (∀ rule : State → Priority, ReturningSafe rule evaluate) ↔ ¬ CrossedScoreChains evaluate := by
  constructor
  · intro safe crossed
    obtain ⟨rule, _, _, path, returns, reverses⟩ := crossedChains_admit_returningReversal evaluate crossed
    exact safe rule path returns reverses
  · intro avoids rule
    apply returningSafe_of_noThree
    intro x w path returns reverses
    exact avoids (crossedChains_of_threeStepReversal evaluate rule path returns reverses)

end UniversalMenuSafety

#print axioms concreteReversal
#print axioms concreteReversalScores
#print axioms fixedPriority_noReversal
#print axioms bothPriorities_noReversal
#print axioms fixedPriority_acceptsReturningPath
#print axioms bothPriorities_acceptsReturningPath
#print axioms bothPriorityReturningPath_noReversal
#print axioms bothPriorities_acceptsThreeStepReturningPath
#print axioms returningReversal_requires_three_steps
#print axioms threeStepReturningReversal
#print axioms constantPriority_path_noReversal
#print axioms returningSafe_iff_avoids_forbidden_assignments
#print axioms returningSafe_of_noThree
#print axioms returningSafe_iff_two_patterns_absent
#print axioms allFocusRules_safe_iff_noCrossedChains

end Nietzsche.N1
