import Std

namespace PlatosKey.PK1.CoordinateInvariance

/-- Sum of a rational function over `Fin d`. -/
def sumFin : {d : Nat} → (Fin d → Rat) → Rat
  | 0, _ => 0
  | _ + 1, f => f 0 + sumFin (fun i => f i.succ)

theorem sumFin_congr {d : Nat} {f g : Fin d → Rat} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [sumFin, h 0]
    rw [ih (fun i => h i.succ)]

theorem sumFin_zero {d : Nat} : sumFin (fun _ : Fin d => (0 : Rat)) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [sumFin, ih]
    exact Rat.add_zero 0

theorem sumFin_add {d : Nat} (f g : Fin d → Rat) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction d with
  | zero =>
    simp only [sumFin]
    exact (Rat.add_zero 0).symm
  | succ d ih =>
    simp only [sumFin, ih]
    grind

theorem sumFin_mul_left {d : Nat} (c : Rat) (f : Fin d → Rat) :
    c * sumFin f = sumFin (fun i => c * f i) := by
  induction d with
  | zero =>
    simp only [sumFin]
    exact Rat.mul_zero c
  | succ d ih =>
    simp only [sumFin, ← ih]
    grind

theorem sumFin_mul_right {d : Nat} (f : Fin d → Rat) (c : Rat) :
    sumFin f * c = sumFin (fun i => f i * c) := by
  induction d with
  | zero =>
    simp only [sumFin]
    exact Rat.zero_mul c
  | succ d ih =>
    simp only [sumFin, ← ih]
    grind

theorem sumFin_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumFin]
    symm
    exact sumFin_zero
  | succ m ih =>
    simp only [sumFin, ih, sumFin_add]

theorem sumFin_sub {d : Nat} (f g : Fin d → Rat) :
    sumFin (fun i => f i - g i) = sumFin f - sumFin g := by
  induction d with
  | zero =>
    simp only [sumFin]
    grind
  | succ d ih =>
    simp only [sumFin, ih]
    grind

/-- Vectors and square matrices over `Rat` in dimension `d`. -/
abbrev Vec (d : Nat) := Fin d → Rat
abbrev Mat (d : Nat) := Fin d → Fin d → Rat

def dot {d : Nat} (v w : Vec d) : Rat :=
  sumFin fun i => v i * w i

def matVec {d : Nat} (A : Mat d) (v : Vec d) : Vec d :=
  fun i => sumFin fun j => A i j * v j

def matTranspose {d : Nat} (A : Mat d) : Mat d :=
  fun i j => A j i

def matMul {d : Nat} (A B : Mat d) : Mat d :=
  fun i k => sumFin fun j => A i j * B j k

def matId (d : Nat) : Mat d :=
  fun i j => if i == j then 1 else 0

/-- An invertible linear reparameterization `A ∈ GL(d, ℚ)`. -/
structure InvMat (d : Nat) where
  mat : Mat d
  inv : Mat d
  left_inv : ∀ i k, matMul inv mat i k = matId d i k
  right_inv : ∀ i k, matMul mat inv i k = matId d i k

theorem dot_matVec_transpose {d : Nat} (A : Mat d) (v w : Vec d) :
    dot (matVec A v) w = dot v (matVec (matTranspose A) w) := by
  unfold dot matVec matTranspose
  have h1 : sumFin (fun i => (sumFin fun j => A i j * v j) * w i) =
      sumFin (fun i => sumFin fun j => A i j * v j * w i) := by
    apply sumFin_congr
    intro i
    exact sumFin_mul_right _ _
  have h2 : sumFin (fun j => v j * sumFin fun i => A i j * w i) =
      sumFin (fun j => sumFin fun i => v j * (A i j * w i)) := by
    apply sumFin_congr
    intro j
    exact sumFin_mul_left _ _
  rw [h1, h2, sumFin_comm]
  apply sumFin_congr
  intro j
  apply sumFin_congr
  intro i
  grind

theorem matVec_assoc {d : Nat} (A B : Mat d) (v : Vec d) :
    matVec A (matVec B v) = matVec (matMul A B) v := by
  funext i
  unfold matVec matMul
  have h1 : sumFin (fun j => A i j * sumFin fun k => B j k * v k) =
      sumFin (fun j => sumFin fun k => A i j * (B j k * v k)) := by
    apply sumFin_congr; intro j; exact sumFin_mul_left _ _
  have h2 : sumFin (fun k => (sumFin fun j => A i j * B j k) * v k) =
      sumFin (fun k => sumFin fun j => A i j * B j k * v k) := by
    apply sumFin_congr; intro k; exact sumFin_mul_right _ _
  rw [h1, h2, sumFin_comm]
  apply sumFin_congr; intro k
  apply sumFin_congr; intro j
  grind

private theorem sumFin_single_id {d : Nat} (i : Fin d) (v : Vec d) :
    sumFin (fun j => matId d i j * v j) = v i := by
  induction d with
  | zero => exact Fin.elim0 i
  | succ d ih =>
    simp only [sumFin]
    cases i using Fin.cases with
    | zero =>
      have h0 : matId (d + 1) 0 0 * v 0 = v 0 := by simp [matId]
      have hrest : sumFin (fun j : Fin d => matId (d + 1) 0 j.succ * v j.succ) = 0 := by
        rw [sumFin_congr (g := fun _ => 0)]
        · exact sumFin_zero
        · intro j
          have hne : ((0 : Fin (d + 1)) == j.succ) = false :=
            beq_false_of_ne (Fin.ne_of_lt (Fin.succ_pos j))
          simp [matId, hne]
      rw [h0, hrest]
      exact Rat.add_zero _
    | succ i' =>
      have h0 : matId (d + 1) i'.succ 0 * v 0 = 0 := by
        have hne : (i'.succ == (0 : Fin (d + 1))) = false :=
          beq_false_of_ne (Fin.succ_ne_zero i')
        simp [matId, hne]
      have hrest : (fun j : Fin d => matId (d + 1) i'.succ j.succ * v j.succ) =
          (fun j : Fin d => matId d i' j * v j.succ) := by
        funext j
        by_cases h : i' = j
        · subst h; simp [matId]
        · have h1 : (i' == j) = false := beq_false_of_ne h
          have h2 : (i'.succ == j.succ) = false :=
            beq_false_of_ne (fun heq => h (Fin.succ_inj.mp heq))
          simp [matId, h1, h2]
      rw [h0, Rat.zero_add, hrest]
      exact ih i' (fun j => v j.succ)

theorem matVec_id {d : Nat} (v : Vec d) : matVec (matId d) v = v := by
  funext i
  exact sumFin_single_id i v

theorem matVec_left_inv {d : Nat} (G : InvMat d) (v : Vec d) :
    matVec G.inv (matVec G.mat v) = v := by
  rw [matVec_assoc]
  have hmul : matMul G.inv G.mat = matId d := by
    funext i k; exact G.left_inv i k
  rw [hmul, matVec_id]

theorem matVec_right_inv {d : Nat} (G : InvMat d) (v : Vec d) :
    matVec G.mat (matVec G.inv v) = v := by
  rw [matVec_assoc]
  have hmul : matMul G.mat G.inv = matId d := by
    funext i k; exact G.right_inv i k
  rw [hmul, matVec_id]

/-- A bilinear / linear-readout representation model: encoder `h` and readout/unembedding `u`. -/
structure RepModel (X Y : Type) (d : Nat) where
  h : X → Vec d
  u : Y → Vec d

/-- Logit score assigned to `(x, y)`. -/
def logit {X Y : Type} {d : Nat} (M : RepModel X Y d) (x : X) (y : Y) : Rat :=
  dot (M.h x) (M.u y)

/-- Reparameterizing `M` by `G ∈ GL(d, ℚ)`: `h' = G h`, `u' = (G⁻¹)ᵀ u`. -/
def reparam {X Y : Type} {d : Nat} (M : RepModel X Y d) (G : InvMat d) : RepModel X Y d where
  h x := matVec G.mat (M.h x)
  u y := matVec (matTranspose G.inv) (M.u y)

/-- 1. Exact behavioral invariance: every `G ∈ GL(d, ℚ)` reparameterization preserves every logit. -/
theorem reparam_preserves_logits {X Y : Type} {d : Nat}
    (M : RepModel X Y d) (G : InvMat d) (x : X) (y : Y) :
    logit (reparam M G) x y = logit M x y := by
  unfold logit reparam
  rw [dot_matVec_transpose]
  have htr : matTranspose G.mat = matTranspose G.mat := rfl
  -- Move `(G⁻¹)ᵀ` to the left onto `G h x` via `dot_matVec_transpose` in reverse:
  have hdot : dot (matVec G.mat (M.h x)) (matVec (matTranspose G.inv) (M.u y)) =
      dot (matVec G.inv (matVec G.mat (M.h x))) (M.u y) := by
    have h := dot_matVec_transpose G.inv (matVec G.mat (M.h x)) (M.u y)
    exact h.symm
  rw [← dot_matVec_transpose, hdot, matVec_left_inv]

/-- 2. Exact `GL(d)` invariance of linear compositionality (parallelogram analogies):
    `h(a) - h(b) = h(c) - h(d)` holds iff it holds after ANY invertible linear reparameterization. -/
theorem linear_compositionality_invariant {X Y : Type} {d : Nat}
    (M : RepModel X Y d) (G : InvMat d) (a b c e : X) :
    (∀ i, M.h a i - M.h b i = M.h c i - M.h e i) ↔
      (∀ i, (reparam M G).h a i - (reparam M G).h b i = (reparam M G).h c i - (reparam M G).h e i) := by
  have hlin : ∀ (A : Mat d) (v1 v2 v3 v4 : Vec d),
      (∀ j, v1 j - v2 j = v3 j - v4 j) →
      ∀ i, matVec A v1 i - matVec A v2 i = matVec A v3 i - matVec A v4 i := by
    intro A v1 v2 v3 v4 h i
    unfold matVec
    rw [← sumFin_sub, ← sumFin_sub]
    apply sumFin_congr
    intro j
    have hj := h j
    grind
  constructor
  · intro h
    exact hlin G.mat (M.h a) (M.h b) (M.h c) (M.h e) h
  · intro h
    have hback := hlin G.inv _ _ _ _ h
    intro i
    have hi := hback i
    simp only [reparam] at hi
    rw [congrFun (matVec_left_inv G (M.h a)) i,
        congrFun (matVec_left_inv G (M.h b)) i,
        congrFun (matVec_left_inv G (M.h c)) i,
        congrFun (matVec_left_inv G (M.h e)) i] at hi
    exact hi

/-- 3. Exact `GL(d)` invariance of steering interventions and dual-space zero side effects:
    shifting `h(x)` by `α · v` changes `logit(x, y)` by `α · dot(v, u(y))`, identically
    before and after any `GL(d)` reparameterization (`v' = G v`). -/
theorem steering_intervention_invariant {X Y : Type} {d : Nat}
    (M : RepModel X Y d) (G : InvMat d) (v : Vec d) (α : Rat) (x : X) (y : Y) :
    dot (fun i => (reparam M G).h x i + α * matVec G.mat v i) ((reparam M G).u y) -
        logit (reparam M G) x y =
      α * dot v (M.u y) := by
  have hadd : ∀ (a b w : Vec d), dot (fun i => a i + b i) w = dot a w + dot b w := by
    intro a b w
    unfold dot
    have hfun : (fun i => (a i + b i) * w i) = (fun i => a i * w i + b i * w i) := by
      funext i; grind
    rw [hfun, sumFin_add]
  have hsmul : ∀ (c : Rat) (a w : Vec d), dot (fun i => c * a i) w = c * dot a w := by
    intro c a w
    unfold dot
    rw [sumFin_mul_left]
    apply sumFin_congr; intro i; grind
  rw [hadd, hsmul]
  change logit (reparam M G) x y + α * dot (matVec G.mat v) ((reparam M G).u y) -
      logit (reparam M G) x y = α * dot v (M.u y)
  have hdual : dot (matVec G.mat v) ((reparam M G).u y) = dot v (M.u y) := by
    unfold reparam
    have h := dot_matVec_transpose G.inv (matVec G.mat v) (M.u y)
    rw [← h, matVec_left_inv]
  rw [hdual]
  grind

/-! ### 4. Coordinate-artifact witness: primal Euclidean orthogonality fails under shear -/

/-- Shear matrix `[[1, 1], [0, 1]]` and its inverse `[[1, -1], [0, 1]]` in `GL(2, ℚ)`. -/
def shear2 : InvMat 2 where
  mat i j := if i == 0 then 1 else if j == 1 then 1 else 0
  inv i j := if i == 0 && j == 0 then 1 else if i == 0 && j == 1 then -1 else if i == 1 && j == 1 then 1 else 0
  left_inv := by decide +kernel
  right_inv := by decide +kernel

def e0 : Vec 2 := fun i => if i == 0 then 1 else 0
def e1 : Vec 2 := fun i => if i == 1 then 1 else 0

/-- Primal Euclidean orthogonality is a coordinate artifact: `e0` and `e1` are orthogonal
    (`dot e0 e1 = 0`), yet under the behavior-preserving shear `shear2 ∈ GL(2, ℚ)`,
    `dot (shear2 e0) (shear2 e1) = 1 ≠ 0`. -/
theorem euclidean_orthogonality_is_artifact :
    dot e0 e1 = 0 ∧ dot (matVec shear2.mat e0) (matVec shear2.mat e1) = 1 := by
  decide +kernel

#print axioms reparam_preserves_logits
#print axioms linear_compositionality_invariant
#print axioms steering_intervention_invariant
#print axioms euclidean_orthogonality_is_artifact

end PlatosKey.PK1.CoordinateInvariance
