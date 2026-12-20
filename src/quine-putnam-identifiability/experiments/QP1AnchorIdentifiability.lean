namespace QuinePutnam.QP1.AnchorIdentifiability

/-- A finite relational structure on `Fin n` with one binary relation. -/
structure RelStruct (n : Nat) where
  rel : Fin n → Fin n → Bool

/-- A permutation (bijection) of `Fin n`. -/
structure Perm (n : Nat) where
  toFun : Fin n → Fin n
  invFun : Fin n → Fin n
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ x, toFun (invFun x) = x

def Perm.id (n : Nat) : Perm n where
  toFun := fun x => x
  invFun := fun x => x
  left_inv := fun _ => rfl
  right_inv := fun _ => rfl

/-- Putnam's pushforward interpretation of `M` along a permutation `π`. -/
def pushforward {n : Nat} (M : RelStruct n) (π : Perm n) : RelStruct n where
  rel x y := M.rel (π.invFun x) (π.invFun y)

/-- Putnam's permutation theorem: every permutation preserves relational truth under
    the pushforward interpretation. -/
theorem putnam_pushforward_preserves_rel {n : Nat} (M : RelStruct n) (π : Perm n) (x y : Fin n) :
    (pushforward M π).rel (π.toFun x) (π.toFun y) = M.rel x y := by
  simp [pushforward, π.left_inv]

/-- Lewisian relation eligibility: `π` preserves the actual relation `M.rel` (an automorphism). -/
def IsAut {n : Nat} (M : RelStruct n) (π : Perm n) : Prop :=
  ∀ x y : Fin n, M.rel (π.toFun x) (π.toFun y) = M.rel x y

/-- Pointwise anchoring on a predicate `A : Fin n → Bool`. -/
def FixesPointwise {n : Nat} (A : Fin n → Bool) (π : Perm n) : Prop :=
  ∀ x, A x = true → π.toFun x = x

/-- Setwise anchoring on a category `S : Fin n → Bool`. -/
def FixesSetwise {n : Nat} (S : Fin n → Bool) (π : Perm n) : Prop :=
  ∀ x, S (π.toFun x) = S x

/-- An object `x` is uniquely identified by an admissible set `G` of permutations when every
    `π ∈ G` fixes `x`. -/
def ObjectIdentified {n : Nat} (G : Perm n → Prop) (x : Fin n) : Prop :=
  ∀ π, G π → π.toFun x = x

/-- The orbit of `x` under `G`. -/
def InOrbit {n : Nat} (G : Perm n → Prop) (x y : Fin n) : Prop :=
  ∃ π, G π ∧ π.toFun x = y

/-- Global identifiability: every admissible permutation is the identity. -/
def GloballyIdentified {n : Nat} (G : Perm n → Prop) : Prop :=
  ∀ π, G π → ∀ x, π.toFun x = x

/-- Exact local characterization: when `id ∈ G`, an object `x` is uniquely identified
    if and only if its `G`-orbit is the singleton `{x}`. -/
theorem object_identified_iff_orbit_singleton {n : Nat} (G : Perm n → Prop)
    (hid : G (Perm.id n)) (x : Fin n) :
    ObjectIdentified G x ↔ ∀ y, InOrbit G x y ↔ y = x := by
  constructor
  · intro h y
    constructor
    · rintro ⟨π, hG, hπ⟩
      rw [← hπ, h π hG]
    · intro hy
      subst hy
      exact ⟨Perm.id n, hid, rfl⟩
  · intro horb π hG
    exact (horb (π.toFun x)).mp ⟨π, hG, rfl⟩

/-- Exact global characterization: all objects are identified if and only if every object's
    orbit is a singleton (equivalently, the admissible stabilizer is trivial). -/
theorem global_identified_iff_all_orbits_singleton {n : Nat} (G : Perm n → Prop)
    (hid : G (Perm.id n)) :
    GloballyIdentified G ↔ ∀ x y, InOrbit G x y ↔ y = x := by
  constructor
  · intro hglob x
    exact (object_identified_iff_orbit_singleton G hid x).mp (fun π hG => hglob π hG x)
  · intro horb π hG x
    exact ((object_identified_iff_orbit_singleton G hid x).mpr (horb x)) π hG

/-- Pointwise anchoring is at least as strong as setwise anchoring on the same set `S`. -/
theorem fixesSetwise_of_fixesPointwise {n : Nat} (S : Fin n → Bool) (π : Perm n)
    (hpt : FixesPointwise S π) : FixesSetwise S π := by
  intro x
  cases hx : S x with
  | true => rw [hpt x hx, hx]
  | false =>
    cases hpx : S (π.toFun x) with
    | false => rfl
    | true =>
      have hfix := hpt (π.toFun x) hpx
      have hinj : π.toFun x = x := by
        have := congrArg π.invFun hfix
        rw [π.left_inv, π.left_inv] at this
        exact this
      rw [hinj, hx] at hpx
      cases hpx

/-! ### Concrete 4-element structures and separation witnesses -/

/-- Directed 4-cycle: `0 → 1 → 2 → 3 → 0`. -/
def dirCycle4 : RelStruct 4 where
  rel x y := (x.val + 1) % 4 == y.val

/-- Undirected 4-cycle: `0 - 1 - 2 - 3 - 0`. -/
def undirCycle4 : RelStruct 4 where
  rel x y := (x.val + 1) % 4 == y.val || (y.val + 1) % 4 == x.val

/-- Asymmetric 4-node directed path: `0 → 1 → 2 → 3`. -/
def path4 : RelStruct 4 where
  rel x y := x.val + 1 == y.val

/-- On `dirCycle4`, anchoring a single object `{0}` uniquely identifies all 4 objects. -/
theorem dirCycle4_single_anchor_identifies :
    GloballyIdentified (fun π : Perm 4 => IsAut dirCycle4 π ∧ FixesPointwise (fun x => x == 0) π) := by
  rintro π ⟨haut, hfix⟩ x
  have h0 : π.toFun 0 = 0 := hfix 0 rfl
  have step : ∀ a b : Fin 4, dirCycle4.rel a b = true → dirCycle4.rel (π.toFun a) (π.toFun b) = true :=
    fun a b hab => by rw [haut a b]; exact hab
  have uniqNext : ∀ a b c : Fin 4, dirCycle4.rel a b = true → dirCycle4.rel a c = true → b = c := by
    decide
  have h1 : π.toFun 1 = 1 := by
    have e := step 0 1 (by decide)
    rw [h0] at e
    exact uniqNext 0 (π.toFun 1) 1 e (by decide)
  have h2 : π.toFun 2 = 2 := by
    have e := step 1 2 (by decide)
    rw [h1] at e
    exact uniqNext 1 (π.toFun 2) 2 e (by decide)
  have h3 : π.toFun 3 = 3 := by
    have e := step 2 3 (by decide)
    rw [h2] at e
    exact uniqNext 2 (π.toFun 3) 3 e (by decide)
  match x with
  | ⟨0, _⟩ => exact h0
  | ⟨1, _⟩ => exact h1
  | ⟨2, _⟩ => exact h2
  | ⟨3, _⟩ => exact h3

/-- Half-turn rotation of `Fin 4`: `x ↦ (x + 2) mod 4`. -/
def halfTurn4 : Perm 4 where
  toFun x := ⟨(x.val + 2) % 4, Nat.mod_lt _ (by omega)⟩
  invFun x := ⟨(x.val + 2) % 4, Nat.mod_lt _ (by omega)⟩
  left_inv := by decide
  right_inv := by decide

/-- On `dirCycle4`, anchoring `{0, 2}` setwise leaves EVERY object ambiguous (half-turn survives). -/
theorem dirCycle4_setwise_anchor_ambiguous :
    IsAut dirCycle4 halfTurn4 ∧
    FixesSetwise (fun x : Fin 4 => x == 0 || x == 2) halfTurn4 ∧
    ∀ x : Fin 4, halfTurn4.toFun x ≠ x := by
  unfold IsAut FixesSetwise
  refine ⟨?_, ?_, ?_⟩ <;> decide

/-- Reflection of `undirCycle4` fixing `0` and `2`, swapping `1` and `3`. -/
def reflect13 : Perm 4 where
  toFun x := if x == 1 then 3 else if x == 3 then 1 else x
  invFun x := if x == 1 then 3 else if x == 3 then 1 else x
  left_inv := by decide
  right_inv := by decide

/-- On `undirCycle4`, anchoring `{0}` alone leaves `1` and `3` ambiguous. -/
theorem undirCycle4_single_anchor_ambiguous :
    IsAut undirCycle4 reflect13 ∧
    FixesPointwise (fun x : Fin 4 => x == 0) reflect13 ∧
    reflect13.toFun 1 = 3 := by
  unfold IsAut FixesPointwise
  refine ⟨?_, ?_, ?_⟩ <;> decide

/-- On `undirCycle4`, anchoring `{0, 1}` uniquely identifies all 4 objects. -/
theorem undirCycle4_pair_anchor_identifies :
    GloballyIdentified (fun π : Perm 4 =>
      IsAut undirCycle4 π ∧ FixesPointwise (fun x => x == 0 || x == 1) π) := by
  rintro π ⟨haut, hfix⟩ x
  have h0 : π.toFun 0 = 0 := hfix 0 rfl
  have h1 : π.toFun 1 = 1 := hfix 1 rfl
  have inj : ∀ a b : Fin 4, π.toFun a = π.toFun b → a = b := by
    intro a b hab
    have := congrArg π.invFun hab
    rw [π.left_inv, π.left_inv] at this
    exact this
  have h2 : π.toFun 2 = 2 := by
    have e12 : undirCycle4.rel 1 (π.toFun 2) = true := by
      have := haut 1 2
      rw [h1] at this
      exact this.trans (by decide)
    have hne0 : π.toFun 2 ≠ 0 := fun h => by
      have := inj 2 0 (h.trans h0.symm)
      cases this
    have hcases : π.toFun 2 = 0 ∨ π.toFun 2 = 1 ∨ π.toFun 2 = 2 ∨ π.toFun 2 = 3 := by
      match π.toFun 2 with
      | ⟨0, _⟩ => exact Or.inl rfl
      | ⟨1, _⟩ => exact Or.inr (Or.inl rfl)
      | ⟨2, _⟩ => exact Or.inr (Or.inr (Or.inl rfl))
      | ⟨3, _⟩ => exact Or.inr (Or.inr (Or.inr rfl))
    rcases hcases with hv | hv | hv | hv
    · exact absurd hv hne0
    · rw [hv] at e12; cases e12
    · exact hv
    · rw [hv] at e12; cases e12
  have h3 : π.toFun 3 = 3 := by
    have hne0 : π.toFun 3 ≠ 0 := fun h => by cases inj 3 0 (h.trans h0.symm)
    have hne1 : π.toFun 3 ≠ 1 := fun h => by cases inj 3 1 (h.trans h1.symm)
    have hne2 : π.toFun 3 ≠ 2 := fun h => by cases inj 3 2 (h.trans h2.symm)
    match hv : π.toFun 3 with
    | ⟨0, _⟩ => exact absurd hv hne0
    | ⟨1, _⟩ => exact absurd hv hne1
    | ⟨2, _⟩ => exact absurd hv hne2
    | ⟨3, _⟩ => rfl
  match x with
  | ⟨0, _⟩ => exact h0
  | ⟨1, _⟩ => exact h1
  | ⟨2, _⟩ => exact h2
  | ⟨3, _⟩ => exact h3

/-- On `path4` (`0 → 1 → 2 → 3`), Lewisian relation eligibility alone identifies every object
    with ZERO anchors (`Aut(path4) = {id}`). -/
theorem path4_zero_anchors_identifies :
    GloballyIdentified (IsAut path4) := by
  intro π haut x
  have step : ∀ a b : Fin 4, path4.rel a b = true → path4.rel (π.toFun a) (π.toFun b) = true :=
    fun a b hab => by rw [haut a b]; exact hab
  have h01 := step 0 1 (by decide)
  have h12 := step 1 2 (by decide)
  have h23 := step 2 3 (by decide)
  have val_step : ∀ a b : Fin 4, path4.rel a b = true → a.val + 1 = b.val := by decide
  have v01 := val_step _ _ h01
  have v12 := val_step _ _ h12
  have v23 := val_step _ _ h23
  have lt3 := (π.toFun 3).isLt
  have h0 : π.toFun 0 = 0 := Fin.ext (by omega)
  have h1 : π.toFun 1 = 1 := Fin.ext (by omega)
  have h2 : π.toFun 2 = 2 := Fin.ext (by omega)
  have h3 : π.toFun 3 = 3 := Fin.ext (by omega)
  match x with
  | ⟨0, _⟩ => exact h0
  | ⟨1, _⟩ => exact h1
  | ⟨2, _⟩ => exact h2
  | ⟨3, _⟩ => exact h3

#print axioms putnam_pushforward_preserves_rel
#print axioms object_identified_iff_orbit_singleton
#print axioms global_identified_iff_all_orbits_singleton
#print axioms fixesSetwise_of_fixesPointwise
#print axioms dirCycle4_single_anchor_identifies
#print axioms dirCycle4_setwise_anchor_ambiguous
#print axioms undirCycle4_single_anchor_ambiguous
#print axioms undirCycle4_pair_anchor_identifies
#print axioms path4_zero_anchors_identifies

end QuinePutnam.QP1.AnchorIdentifiability
