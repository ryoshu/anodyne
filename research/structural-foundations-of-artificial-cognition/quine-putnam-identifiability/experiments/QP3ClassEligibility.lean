namespace QuinePutnam.QP3.ClassEligibility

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

def Perm.comp {n : Nat} (σ π : Perm n) : Perm n where
  toFun := fun x => σ.toFun (π.toFun x)
  invFun := fun x => π.invFun (σ.invFun x)
  left_inv := fun x => by simp [σ.left_inv, π.left_inv]
  right_inv := fun x => by simp [π.right_inv, σ.right_inv]

def Perm.symm {n : Nat} (π : Perm n) : Perm n where
  toFun := π.invFun
  invFun := π.toFun
  left_inv := π.right_inv
  right_inv := π.left_inv

def pushforward {n : Nat} (M : RelStruct n) (π : Perm n) : RelStruct n where
  rel x y := M.rel (π.invFun x) (π.invFun y)

def IsAut {n : Nat} (M : RelStruct n) (π : Perm n) : Prop :=
  ∀ x y : Fin n, M.rel (π.toFun x) (π.toFun y) = M.rel x y

def RelEq {n : Nat} (M1 M2 : RelStruct n) : Prop :=
  ∀ x y : Fin n, M1.rel x y = M2.rel x y

def IsIso {n : Nat} (M1 M2 : RelStruct n) (π : Perm n) : Prop :=
  RelEq (pushforward M1 π) M2

/-- Class-level Lewisian eligibility: `π` is admissible when `pushforward M π` lands
    in the class `E` of eligible (natural) relations. -/
def EligiblePerm {n : Nat} (M : RelStruct n) (E : RelStruct n → Prop) (π : Perm n) : Prop :=
  ∃ M', E M' ∧ IsIso M M' π

theorem isAut_iff_iso_self {n : Nat} (M : RelStruct n) (π : Perm n) :
    IsAut M π ↔ IsIso M M π := by
  constructor
  · intro haut x y
    have h := haut (π.invFun x) (π.invFun y)
    simp only [pushforward, π.right_inv] at h ⊢
    exact h.symm
  · intro hiso x y
    have h := hiso (π.toFun x) (π.toFun y)
    simp only [pushforward, π.left_inv] at h
    exact h.symm

/-- Exact coset characterization: two permutations landing on the same eligible target `M'`
    differ by an automorphism of `M`. -/
theorem same_target_iff_aut_coset {n : Nat} (M M' : RelStruct n) (π σ : Perm n)
    (hπ : IsIso M M' π) (hσ : IsIso M M' σ) :
    IsAut M (σ.symm.comp π) := by
  intro x y
  have h1 := hπ (π.toFun x) (π.toFun y)
  have h2 := hσ (π.toFun x) (π.toFun y)
  simp only [pushforward, π.left_inv] at h1
  simp only [pushforward] at h2
  simp only [Perm.comp, Perm.symm]
  exact h2.trans h1.symm

/-- Main characterization: when `M ∈ E`, class-level Lewisian eligibility globally identifies
    every object if and only if `Aut(M) = {id}` AND no distinct `M' ∈ E` is isomorphic to `M`. -/
theorem classEligibility_identifies_iff {n : Nat} (M : RelStruct n) (E : RelStruct n → Prop)
    (hME : E M) :
    (∀ π, EligiblePerm M E π → ∀ x, π.toFun x = x) ↔
      (∀ π, IsAut M π → ∀ x, π.toFun x = x) ∧
      (∀ M', E M' → (∃ π, IsIso M M' π) → RelEq M M') := by
  constructor
  · intro hall
    refine ⟨?_, ?_⟩
    · intro π haut x
      exact hall π ⟨M, hME, (isAut_iff_iso_self M π).mp haut⟩ x
    · rintro M' hM' ⟨π, hiso⟩ x y
      have hid : ∀ z, π.toFun z = z := hall π ⟨M', hM', hiso⟩
      have hinv : ∀ z, π.invFun z = z := fun z => by
        have := congrArg π.invFun (hid z)
        simpa [π.left_inv] using this.symm
      have h := hiso x y
      simpa [pushforward, hinv] using h
  · rintro ⟨hrig, huniq⟩ π ⟨M', hM', hiso⟩ x
    have hsame : RelEq M M' := huniq M' hM' ⟨π, hiso⟩
    have hisoSelf : IsIso M M π := fun a b => (hiso a b).trans (hsame a b).symm
    exact hrig π ((isAut_iff_iso_self M π).mpr hisoSelf) x

/-! ### Concrete witness: `path4` and its equally natural converse `path4Rev` -/

def path4 : RelStruct 4 where
  rel x y := x.val + 1 == y.val

def path4Rev : RelStruct 4 where
  rel x y := y.val + 1 == x.val

def rev4 : Perm 4 where
  toFun x := ⟨3 - x.val, by omega⟩
  invFun x := ⟨3 - x.val, by omega⟩
  left_inv := by decide
  right_inv := by decide

/-- Even though `Aut(path4) = {id}`, admitting the converse relation `path4Rev` in the
    eligible class `E = {path4, path4Rev}` makes EVERY object ambiguous under `rev4`. -/
theorem path4_converse_breaks_eligibility :
    IsIso path4 path4Rev rev4 ∧ ∀ x : Fin 4, rev4.toFun x ≠ x := by
  unfold IsIso RelEq pushforward
  refine ⟨?_, ?_⟩ <;> decide

/-- Anchoring a single object `{0}` eliminates `rev4` and restores global identifiability
    even when `E = {path4, path4Rev}` admits both directions. -/
theorem path4_converse_rescued_by_single_anchor :
    ∀ π : Perm 4,
      EligiblePerm path4 (fun M' => RelEq M' path4 ∨ RelEq M' path4Rev) π →
      π.toFun 0 = 0 →
      ∀ x : Fin 4, π.toFun x = x := by
  rintro π ⟨M', hM', hiso⟩ h0 x
  have hinv0 : π.invFun 0 = 0 := by
    have := congrArg π.invFun h0
    simpa [π.left_inv] using this.symm
  cases hM' with
  | inl hEq =>
    have hisoSelf : IsIso path4 path4 π := fun a b => (hiso a b).trans (hEq a b)
    have haut : IsAut path4 π := (isAut_iff_iso_self path4 π).mpr hisoSelf
    have step : ∀ a b : Fin 4, path4.rel a b = true → path4.rel (π.toFun a) (π.toFun b) = true :=
      fun a b hab => by rw [haut a b]; exact hab
    have val_step : ∀ a b : Fin 4, path4.rel a b = true → a.val + 1 = b.val := by decide
    have v01 := val_step _ _ (step 0 1 (by decide))
    have v12 := val_step _ _ (step 1 2 (by decide))
    have v23 := val_step _ _ (step 2 3 (by decide))
    have lt3 := (π.toFun 3).isLt
    have f0 : π.toFun 0 = 0 := Fin.ext (by omega)
    have f1 : π.toFun 1 = 1 := Fin.ext (by omega)
    have f2 : π.toFun 2 = 2 := Fin.ext (by omega)
    have f3 : π.toFun 3 = 3 := Fin.ext (by omega)
    match x with
    | ⟨0, _⟩ => exact f0
    | ⟨1, _⟩ => exact f1
    | ⟨2, _⟩ => exact f2
    | ⟨3, _⟩ => exact f3
  | inr hRev =>
    -- If pushforward path4 π = path4Rev, then path4Rev.rel (π 0) (π 1) = path4.rel 0 1 = true.
    -- Since π 0 = 0, path4Rev.rel 0 (π 1) = true, i.e., (π 1).val + 1 = 0, impossible!
    have h := hiso (π.toFun 0) (π.toFun 1)
    have h' := h.trans (hRev (π.toFun 0) (π.toFun 1))
    simp only [pushforward, π.left_inv, h0] at h'
    rw [hinv0] at h'
    have htrue : path4Rev.rel 0 (π.toFun 1) = true := h'.symm.trans (by decide)
    have hbad : ∀ y : Fin 4, path4Rev.rel 0 y = false := by decide
    rw [hbad] at htrue
    cases htrue

#print axioms isAut_iff_iso_self
#print axioms same_target_iff_aut_coset
#print axioms classEligibility_identifies_iff
#print axioms path4_converse_breaks_eligibility
#print axioms path4_converse_rescued_by_single_anchor

end QuinePutnam.QP3.ClassEligibility
