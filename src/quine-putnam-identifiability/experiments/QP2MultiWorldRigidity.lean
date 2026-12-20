namespace QuinePutnam.QP2.MultiWorldRigidity

structure RelStruct (n : Nat) where
  rel : Fin n → Fin n → Bool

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

def IsAut {n : Nat} (M : RelStruct n) (π : Perm n) : Prop :=
  ∀ x y : Fin n, M.rel (π.toFun x) (π.toFun y) = M.rel x y

/-- A multi-world relational model: `k` possible worlds over domain `Fin n`. -/
abbrev MultiWorld (n k : Nat) := Fin k → RelStruct n

/-- Cross-world rigid admissibility: one permutation `π` is an automorphism of EVERY world. -/
def IsRigidAut {n k : Nat} (W : MultiWorld n k) (π : Perm n) : Prop :=
  ∀ w : Fin k, IsAut (W w) π

/-- World-dependent admissibility: each world `w` may pick its own automorphism `π w`. -/
def IsWorldDependentAut {n k : Nat} (W : MultiWorld n k) (πs : Fin k → Perm n) : Prop :=
  ∀ w : Fin k, IsAut (W w) (πs w)

/-- World-dependent Putnam permutations identify all objects in all worlds if and only if
    EVERY individual world has trivial automorphism group. -/
theorem worldDependent_identifies_iff_each_world_rigid {n k : Nat} (W : MultiWorld n k) :
    (∀ πs, IsWorldDependentAut W πs → ∀ w x, (πs w).toFun x = x) ↔
      ∀ w π, IsAut (W w) π → ∀ x, π.toFun x = x := by
  constructor
  · intro hall w π hπ x
    let πs : Fin k → Perm n := fun w' => if w' == w then π else Perm.id n
    have hwd : IsWorldDependentAut W πs := by
      intro w'
      by_cases heq : w' == w
      · have hw : w' = w := eq_of_beq heq
        subst hw
        simpa [πs] using hπ
      · simp only [πs, heq, Bool.false_eq_true, ↓reduceIte]
        intro a b; rfl
    have h := hall πs hwd w x
    simpa [πs] using h
  · intro heach πs hwd w x
    exact heach w (πs w) (hwd w) x

/-! ### Concrete 2-world witness: misaligned 4-cycles -/

/-- World 0: directed 4-cycle `0 → 1 → 2 → 3 → 0`. -/
def cycle0123 : RelStruct 4 where
  rel x y := (x.val + 1) % 4 == y.val

/-- World 1: directed 4-cycle `0 → 2 → 1 → 3 → 0`. -/
def cycle0213 : RelStruct 4 where
  rel x y :=
    (x.val == 0 && y.val == 2) ||
    (x.val == 2 && y.val == 1) ||
    (x.val == 1 && y.val == 3) ||
    (x.val == 3 && y.val == 0)

def twoMisalignedCycles : MultiWorld 4 2 :=
  fun w => if w.val == 0 then cycle0123 else cycle0213

/-- Nontrivial rotation of World 0 (`0 ↦ 1 ↦ 2 ↦ 3 ↦ 0`). -/
def rot0123 : Perm 4 where
  toFun x := ⟨(x.val + 1) % 4, Nat.mod_lt _ (by omega)⟩
  invFun x := ⟨(x.val + 3) % 4, Nat.mod_lt _ (by omega)⟩
  left_inv := by decide
  right_inv := by decide

/-- Nontrivial rotation of World 1 (`0 ↦ 2 ↦ 1 ↦ 3 ↦ 0`). -/
def rot0213 : Perm 4 where
  toFun x := match x with
    | ⟨0, _⟩ => 2
    | ⟨2, _⟩ => 1
    | ⟨1, _⟩ => 3
    | ⟨3, _⟩ => 0
  invFun x := match x with
    | ⟨2, _⟩ => 0
    | ⟨1, _⟩ => 2
    | ⟨3, _⟩ => 1
    | ⟨0, _⟩ => 3
  left_inv := by decide
  right_inv := by decide

/-- Every individual world in `twoMisalignedCycles` has a fixed-point-free automorphism,
    so world-dependent permutations leave EVERY object ambiguous in EVERY world. -/
theorem misaligned_each_world_individually_ambiguous :
    (IsAut (twoMisalignedCycles 0) rot0123 ∧ ∀ x : Fin 4, rot0123.toFun x ≠ x) ∧
    (IsAut (twoMisalignedCycles 1) rot0213 ∧ ∀ x : Fin 4, rot0213.toFun x ≠ x) := by
  unfold IsAut twoMisalignedCycles
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> decide

/-- Under cross-world rigidity, the two misaligned worlds jointly identify EVERY object
    with ZERO anchors (`Aut(cycle0123) ∩ Aut(cycle0213) = {id}`). -/
theorem misaligned_worlds_jointly_rigid :
    ∀ π : Perm 4, IsRigidAut twoMisalignedCycles π → ∀ x : Fin 4, π.toFun x = x := by
  intro π hrig x
  have h0 : IsAut cycle0123 π := hrig 0
  have h1 : IsAut cycle0213 π := hrig 1
  have step0 : ∀ a b : Fin 4, cycle0123.rel a b = true → cycle0123.rel (π.toFun a) (π.toFun b) = true :=
    fun a b hab => by rw [h0 a b]; exact hab
  have step1 : ∀ a b : Fin 4, cycle0213.rel a b = true → cycle0213.rel (π.toFun a) (π.toFun b) = true :=
    fun a b hab => by rw [h1 a b]; exact hab
  have uniq0 : ∀ a b c : Fin 4, cycle0123.rel a b = true → cycle0123.rel a c = true → b = c := by
    decide
  have hcases : π.toFun 0 = 0 ∨ π.toFun 0 = 1 ∨ π.toFun 0 = 2 ∨ π.toFun 0 = 3 := by
    match π.toFun 0 with
    | ⟨0, _⟩ => exact Or.inl rfl
    | ⟨1, _⟩ => exact Or.inr (Or.inl rfl)
    | ⟨2, _⟩ => exact Or.inr (Or.inr (Or.inl rfl))
    | ⟨3, _⟩ => exact Or.inr (Or.inr (Or.inr rfl))
  rcases hcases with hp0 | hp0 | hp0 | hp0
  · -- π(0) = 0 forces π = id via cycle0123
    have hp1 : π.toFun 1 = 1 := uniq0 0 _ 1 (hp0 ▸ step0 0 1 (by decide)) (by decide)
    have hp2 : π.toFun 2 = 2 := uniq0 1 _ 2 (hp1 ▸ step0 1 2 (by decide)) (by decide)
    have hp3 : π.toFun 3 = 3 := uniq0 2 _ 3 (hp2 ▸ step0 2 3 (by decide)) (by decide)
    match x with
    | ⟨0, _⟩ => exact hp0
    | ⟨1, _⟩ => exact hp1
    | ⟨2, _⟩ => exact hp2
    | ⟨3, _⟩ => exact hp3
  · -- π(0) = 1 forces π = rot0123, which breaks edge 2 → 1 in cycle0213 (maps to 3 → 2)
    have hp1 : π.toFun 1 = 2 := uniq0 1 _ 2 (hp0 ▸ step0 0 1 (by decide)) (by decide)
    have hp2 : π.toFun 2 = 3 := uniq0 2 _ 3 (hp1 ▸ step0 1 2 (by decide)) (by decide)
    have e21 := step1 2 1 (by decide)
    rw [hp2, hp1] at e21
    cases e21
  · -- π(0) = 2 forces π(2) = 0, which breaks edge 0 → 2 in cycle0213 (maps to 2 → 0)
    have hp1 : π.toFun 1 = 3 := uniq0 2 _ 3 (hp0 ▸ step0 0 1 (by decide)) (by decide)
    have hp2 : π.toFun 2 = 0 := uniq0 3 _ 0 (hp1 ▸ step0 1 2 (by decide)) (by decide)
    have e02 := step1 0 2 (by decide)
    rw [hp0, hp2] at e02
    cases e02
  · -- π(0) = 3 forces π(2) = 1, which breaks edge 0 → 2 in cycle0213 (maps to 3 → 1)
    have hp1 : π.toFun 1 = 0 := uniq0 3 _ 0 (hp0 ▸ step0 0 1 (by decide)) (by decide)
    have hp2 : π.toFun 2 = 1 := uniq0 0 _ 1 (hp1 ▸ step0 1 2 (by decide)) (by decide)
    have e02 := step1 0 2 (by decide)
    rw [hp0, hp2] at e02
    cases e02

#print axioms worldDependent_identifies_iff_each_world_rigid
#print axioms misaligned_each_world_individually_ambiguous
#print axioms misaligned_worlds_jointly_rigid

end QuinePutnam.QP2.MultiWorldRigidity
