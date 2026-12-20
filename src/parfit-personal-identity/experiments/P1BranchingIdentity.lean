namespace Parfit.P1.BranchingIdentity

/-- A finite topologically ordered DAG of person-stages and direct psychological-continuity links. -/
structure History (n : Nat) where
  edge : Fin n → Fin n → Bool
  acyclic : ∀ u v, edge u v = true → u.val < v.val

/-- Parfit's Relation R: directed reachability along continuity links. -/
inductive Reach {n : Nat} (H : History n) : Fin n → Fin n → Prop where
  | refl (u : Fin n) : Reach H u u
  | step {u v w : Fin n} : H.edge u v = true → Reach H v w → Reach H u w

theorem reach_trans {n : Nat} {H : History n} {u v w : Fin n}
    (h1 : Reach H u v) (h2 : Reach H v w) : Reach H u w := by
  induction h1 with
  | refl => exact h2
  | step e _ ih => exact .step e (ih h2)

theorem reach_le {n : Nat} {H : History n} {u v : Fin n} (h : Reach H u v) : u.val ≤ v.val := by
  induction h with
  | refl => exact Nat.le_refl _
  | step e _ ih => exact Nat.le_trans (Nat.le_of_lt (H.acyclic _ _ e)) ih

theorem reach_antisymm {n : Nat} {H : History n} {u v : Fin n}
    (h1 : Reach H u v) (h2 : Reach H v u) : u = v :=
  Fin.ext (Nat.le_antisymm (reach_le h1) (reach_le h2))

/-- Comparability under Relation R. -/
def Comparable {n : Nat} (H : History n) (u v : Fin n) : Prop :=
  Reach H u v ∨ Reach H v u

theorem comparable_refl {n : Nat} (H : History n) (u : Fin n) : Comparable H u u :=
  Or.inl (.refl u)

theorem comparable_symm {n : Nat} {H : History n} {u v : Fin n}
    (h : Comparable H u v) : Comparable H v u :=
  h.elim Or.inr Or.inl

/-- A directed path along edges of `H`. -/
inductive DirectedPath {n : Nat} (H : History n) : List (Fin n) → Prop where
  | single (u : Fin n) : DirectedPath H [u]
  | cons {u v : Fin n} {rest : List (Fin n)} :
      H.edge u v = true → DirectedPath H (v :: rest) → DirectedPath H (u :: v :: rest)

def IsSource {n : Nat} (H : History n) (u : Fin n) : Prop :=
  ∀ p : Fin n, H.edge p u = false

def IsSink {n : Nat} (H : History n) (u : Fin n) : Prop :=
  ∀ c : Fin n, H.edge u c = false

/-- A Lewisian four-dimensional worm: a maximal (source-to-sink) directed path in `H`. -/
def IsWorm {n : Nat} (H : History n) (w : List (Fin n)) : Prop :=
  DirectedPath H w ∧
  (∃ s, w.head? = some s ∧ IsSource H s) ∧
  (∃ t, w.getLast? = some t ∧ IsSink H t)

/-- Lewisian co-membership: `u` and `v` lie on a common maximal worm. -/
def InSameWorm {n : Nat} (H : History n) (u v : Fin n) : Prop :=
  ∃ w, IsWorm H w ∧ u ∈ w ∧ v ∈ w

private theorem path_head_reach {n : Nat} {H : History n} {w : List (Fin n)}
    (hp : DirectedPath H w) : ∀ {u : Fin n} {rest : List (Fin n)}, w = u :: rest →
    ∀ {x : Fin n}, x ∈ w → Reach H u x := by
  induction hp with
  | single a =>
    intro u rest heq x hx
    cases heq
    cases hx with
    | head => exact .refl a
    | tail _ h => cases h
  | @cons a b rest' e _ ih =>
    intro u rest heq x hx
    cases heq
    cases hx with
    | head => exact .refl a
    | tail _ h => exact .step e (ih rfl h)

private theorem path_comparable {n : Nat} {H : History n} {w : List (Fin n)}
    (hp : DirectedPath H w) {u v : Fin n} (hu : u ∈ w) (hv : v ∈ w) : Comparable H u v := by
  induction hp with
  | single a =>
    cases hu with
    | head =>
      cases hv with
      | head => exact Or.inl (.refl _)
      | tail _ h => cases h
    | tail _ h => cases h
  | cons e hp' ih =>
    cases hu with
    | head => exact Or.inl (path_head_reach (.cons e hp') rfl hv)
    | tail _ hu' =>
      cases hv with
      | head => exact Or.inr (path_head_reach (.cons e hp') rfl (.tail _ hu'))
      | tail _ hv' => exact ih hu' hv'

private theorem path_append {n : Nat} {H : History n} {p q : List (Fin n)} {m : Fin n}
    (hp : DirectedPath H (p ++ [m])) (hq : DirectedPath H (m :: q)) :
    DirectedPath H (p ++ m :: q) := by
  induction p with
  | nil => exact hq
  | cons a rest ih =>
    cases rest with
    | nil =>
      cases hp with
      | cons e _ => exact .cons e hq
    | cons b tail =>
      cases hp with
      | cons e hp' => exact .cons e (ih hp')

private theorem reach_to_path {n : Nat} {H : History n} {u v : Fin n} (h : Reach H u v) :
    ∃ p : List (Fin n), DirectedPath H (p ++ [v]) ∧ (p ++ [v]).head? = some u := by
  induction h with
  | refl a => exact ⟨[], .single a, rfl⟩
  | @step a b c e _ ih =>
    obtain ⟨p, hp, hhead⟩ := ih
    cases p with
    | nil =>
      simp at hhead
      exact ⟨[a], .cons (hhead ▸ e) (.single c), rfl⟩
    | cons x rest =>
      simp at hhead
      subst hhead
      exact ⟨a :: x :: rest, .cons e hp, rfl⟩

private theorem find_in_edge {n : Nat} (H : History n) (u : Fin n) :
    (∃ p : Fin n, H.edge p u = true) ∨ IsSource H u := by
  let rec go : (k : Nat) → (hk : k ≤ n) →
      (∃ p : Fin n, p.val < k ∧ H.edge p u = true) ∨ (∀ p : Fin n, p.val < k → H.edge p u = false)
    | 0, _ => Or.inr (fun _ h => absurd h (Nat.not_lt_zero _))
    | k + 1, hk =>
      match go k (Nat.le_of_lt hk) with
      | Or.inl ⟨p, hp, he⟩ => Or.inl ⟨p, Nat.lt_succ_of_lt hp, he⟩
      | Or.inr hall =>
        let pk : Fin n := ⟨k, hk⟩
        match he : H.edge pk u with
        | true => Or.inl ⟨pk, Nat.lt_succ_self k, he⟩
        | false =>
          Or.inr fun p hp =>
            match Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hp) with
            | Or.inl hlt => hall p hlt
            | Or.inr heq => by
              have hpeq : p = pk := Fin.ext heq
              rw [hpeq]
              exact he
  match go n (Nat.le_refl n) with
  | Or.inl ⟨p, _, he⟩ => exact Or.inl ⟨p, he⟩
  | Or.inr hall => exact Or.inr (fun p => hall p p.isLt)

private theorem find_out_edge {n : Nat} (H : History n) (u : Fin n) :
    (∃ c : Fin n, H.edge u c = true) ∨ IsSink H u := by
  let rec go : (k : Nat) → (hk : k ≤ n) →
      (∃ c : Fin n, c.val < k ∧ H.edge u c = true) ∨ (∀ c : Fin n, c.val < k → H.edge u c = false)
    | 0, _ => Or.inr (fun _ h => absurd h (Nat.not_lt_zero _))
    | k + 1, hk =>
      match go k (Nat.le_of_lt hk) with
      | Or.inl ⟨c, hc, he⟩ => Or.inl ⟨c, Nat.lt_succ_of_lt hc, he⟩
      | Or.inr hall =>
        let ck : Fin n := ⟨k, hk⟩
        match he : H.edge u ck with
        | true => Or.inl ⟨ck, Nat.lt_succ_self k, he⟩
        | false =>
          Or.inr fun c hc =>
            match Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hc) with
            | Or.inl hlt => hall c hlt
            | Or.inr heq => by
              have hceq : c = ck := Fin.ext heq
              rw [hceq]
              exact he
  match go n (Nat.le_refl n) with
  | Or.inl ⟨c, _, he⟩ => exact Or.inl ⟨c, he⟩
  | Or.inr hall => exact Or.inr (fun c => hall c c.isLt)

private theorem reach_from_source {n : Nat} (H : History n) (u : Fin n) :
    ∃ s : Fin n, IsSource H s ∧ Reach H s u := by
  suffices ∀ k (u : Fin n), u.val ≤ k → ∃ s, IsSource H s ∧ Reach H s u from
    this u.val u (Nat.le_refl _)
  intro k
  induction k with
  | zero =>
    intro u hu
    refine ⟨u, ?_, .refl u⟩
    intro p
    cases he : H.edge p u with
    | false => rfl
    | true =>
      have hlt := H.acyclic p u he
      omega
  | succ k ih =>
    intro u hu
    match find_in_edge H u with
    | Or.inr hsrc => exact ⟨u, hsrc, .refl u⟩
    | Or.inl ⟨p, he⟩ =>
      have hlt := H.acyclic p u he
      obtain ⟨s, hsrc, hreach⟩ := ih p (by omega)
      exact ⟨s, hsrc, reach_trans hreach (.step he (.refl u))⟩

private theorem reach_to_sink {n : Nat} (H : History n) (u : Fin n) :
    ∃ t : Fin n, IsSink H t ∧ Reach H u t := by
  suffices ∀ d (u : Fin n), n - u.val ≤ d → ∃ t, IsSink H t ∧ Reach H u t from
    this (n - u.val) u (Nat.le_refl _)
  intro d
  induction d with
  | zero =>
    intro u hu
    have := u.isLt
    omega
  | succ d ih =>
    intro u hu
    match find_out_edge H u with
    | Or.inr hsnk => exact ⟨u, hsnk, .refl u⟩
    | Or.inl ⟨c, he⟩ =>
      have hlt := H.acyclic u c he
      obtain ⟨t, hsnk, hreach⟩ := ih c (by omega)
      exact ⟨t, hsnk, .step he hreach⟩

private theorem list_head?_append_of_some {α : Type} {xs ys : List α} {a : α}
    (h : xs.head? = some a) : (xs ++ ys).head? = some a := by
  cases xs with
  | nil => cases h
  | cons x _ => simpa using h

private theorem list_getLast?_append_cons {α : Type} (xs : List α) (y : α) (ys : List α) :
    (xs ++ y :: ys).getLast? = (y :: ys).getLast? := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    cases rest with
    | nil => simp
    | cons z tail => simpa using ih

private theorem list_getLast?_append_singleton {α : Type} (xs : List α) (t : α) :
    (xs ++ [t]).getLast? = some t := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    cases rest with
    | nil => rfl
    | cons z tail => simpa using ih

/-- Lewis-Parfit duality: on any finite acyclic history, two stages share a maximal
    Lewisian worm if and only if they are comparable under Parfit's Relation R. -/
theorem inSameWorm_iff_comparable {n : Nat} (H : History n) (u v : Fin n) :
    InSameWorm H u v ↔ Comparable H u v := by
  constructor
  · rintro ⟨w, ⟨hp, _, _⟩, hu, hv⟩
    exact path_comparable hp hu hv
  · intro hcomp
    suffices ∀ a b : Fin n, Reach H a b → InSameWorm H a b by
      cases hcomp with
      | inl h => exact this u v h
      | inr h =>
        obtain ⟨w, hw, hv, hu⟩ := this v u h
        exact ⟨w, hw, hu, hv⟩
    intro a b hab
    obtain ⟨s, hsrc, hsa⟩ := reach_from_source H a
    obtain ⟨t, hsnk, hbt⟩ := reach_to_sink H b
    obtain ⟨p1, hp1, hhead1⟩ := reach_to_path hsa
    obtain ⟨p2, hp2, hhead2⟩ := reach_to_path hab
    obtain ⟨p3, hp3, hhead3⟩ := reach_to_path hbt
    have hp2' : DirectedPath H (a :: (p2 ++ [b]).tail) := by
      cases p2 with
      | nil =>
        simp at hhead2
        exact .single a
      | cons x rest =>
        simp at hhead2
        rw [← hhead2]
        exact hp2
    have hp3' : DirectedPath H (b :: (p3 ++ [t]).tail) := by
      cases p3 with
      | nil =>
        simp at hhead3
        exact .single b
      | cons x rest =>
        simp at hhead3
        rw [← hhead3]
        exact hp3
    have h12 : DirectedPath H ((p1 ++ p2) ++ [b]) := by
      have h : DirectedPath H (p1 ++ a :: (p2 ++ [b]).tail) := path_append hp1 hp2'
      cases p2 with
      | nil =>
        simp at hhead2
        rw [hhead2]
        simpa using h
      | cons x rest =>
        simp at hhead2
        rw [← hhead2] at h
        simpa [List.append_assoc] using h
    have h123 : DirectedPath H ((p1 ++ p2) ++ b :: (p3 ++ [t]).tail) := path_append h12 hp3'
    let w := (p1 ++ p2) ++ b :: (p3 ++ [t]).tail
    refine ⟨w, ⟨h123, ?_, ?_⟩, ?_, ?_⟩
    · refine ⟨s, ?_, hsrc⟩
      have heq : w = (p1 ++ [a]) ++ (p2 ++ [b]).tail ++ (p3 ++ [t]).tail := by
        cases p2 with
        | nil =>
          simp at hhead2
          simp [w, hhead2]
        | cons x rest =>
          simp at hhead2
          simp [w, hhead2, List.append_assoc]
      rw [heq, List.append_assoc]
      exact list_head?_append_of_some hhead1
    · refine ⟨t, ?_, hsnk⟩
      change ((p1 ++ p2) ++ b :: (p3 ++ [t]).tail).getLast? = some t
      rw [list_getLast?_append_cons]
      cases p3 with
      | nil =>
        simp at hhead3
        simp [hhead3]
      | cons x rest =>
        simp at hhead3
        change (b :: (rest ++ [t])).getLast? = some t
        simpa using list_getLast?_append_singleton (b :: rest) t
    · cases p2 with
      | nil =>
        simp at hhead2
        simp [w, hhead2]
      | cons x rest =>
        simp at hhead2
        simp [w, hhead2]
    · simp [w]

def IsEquiv {α : Type} (R : α → α → Prop) : Prop :=
  (∀ x, R x x) ∧ (∀ x y, R x y → R y x) ∧ (∀ x y z, R x y → R y z → R x z)

def NoGenuineFission {n : Nat} (H : History n) : Prop :=
  ∀ u v1 v2, Reach H u v1 → Reach H u v2 → Comparable H v1 v2

def NoGenuineFusion {n : Nat} (H : History n) : Prop :=
  ∀ u1 u2 v, Reach H u1 v → Reach H u2 v → Comparable H u1 u2

/-- Exact characterization of when Lewisian worm co-membership is an equivalence relation. -/
theorem inSameWorm_equiv_iff_no_fission_or_fusion {n : Nat} (H : History n) :
    IsEquiv (InSameWorm H) ↔ NoGenuineFission H ∧ NoGenuineFusion H := by
  have heq : ∀ u v, InSameWorm H u v ↔ Comparable H u v := inSameWorm_iff_comparable H
  constructor
  · rintro ⟨_, _, htrans⟩
    refine ⟨?_, ?_⟩
    · intro u v1 v2 h1 h2
      have c1 : InSameWorm H v1 u := (heq v1 u).mpr (Or.inr h1)
      have c2 : InSameWorm H u v2 := (heq u v2).mpr (Or.inl h2)
      exact (heq v1 v2).mp (htrans v1 u v2 c1 c2)
    · intro u1 u2 v h1 h2
      have c1 : InSameWorm H u1 v := (heq u1 v).mpr (Or.inl h1)
      have c2 : InSameWorm H v u2 := (heq v u2).mpr (Or.inr h2)
      exact (heq u1 u2).mp (htrans u1 v u2 c1 c2)
  · rintro ⟨hnofis, hnofus⟩
    refine ⟨fun x => (heq x x).mpr (comparable_refl H x),
      fun x y h => (heq y x).mpr (comparable_symm ((heq x y).mp h)), ?_⟩
    intro a b c hab hbc
    rw [heq] at hab hbc ⊢
    cases hab with
    | inl h1 =>
      cases hbc with
      | inl h2 => exact Or.inl (reach_trans h1 h2)
      | inr h2 => exact hnofus a c b h1 h2
    | inr h1 =>
      cases hbc with
      | inl h2 => exact hnofis b a c h1 h2
      | inr h2 => exact Or.inr (reach_trans h2 h1)

/-! ### Persistence criteria and the four axioms -/

abbrev Criterion := ∀ {n : Nat}, History n → Fin n → Fin n → Prop

/-- Two-stage linear history `0 → 1`. -/
def line2 : History 2 where
  edge u v := u.val == 0 && v.val == 1
  acyclic := by decide

/-- Three-stage fission history `0 → 1`, `0 → 2`. -/
def fork3 : History 3 where
  edge u v := u.val == 0 && (v.val == 1 || v.val == 2)
  acyclic := by decide

/-- Three-stage triangle with transitive shortcut `0 → 1 → 2` and `0 → 2`. -/
def shortcutTriangle : History 3 where
  edge u v := (u.val == 0 && (v.val == 1 || v.val == 2)) || (u.val == 1 && v.val == 2)
  acyclic := by decide

/-- An edge-preserving, edge-reflecting embedding of `H1` into `H2` (formalizing Only `x` and `y`). -/
structure Embedding {n m : Nat} (H1 : History n) (H2 : History m) where
  map : Fin n → Fin m
  inj : ∀ u v, map u = map v → u = v
  edge_iff : ∀ u v, H2.edge (map u) (map v) = H1.edge u v

def DirectLinkOnLinear (P : Criterion) : Prop :=
  P line2 0 1

def Intrinsic (P : Criterion) : Prop :=
  ∀ {n m} {H1 : History n} {H2 : History m} (f : Embedding H1 H2) (u v : Fin n),
    P H1 u v → P H2 (f.map u) (f.map v)

def EquivCriterion (P : Criterion) : Prop :=
  ∀ {n} (H : History n), IsEquiv (P H)

def OneOneCriterion (P : Criterion) : Prop :=
  ∀ {n} (H : History n) (u v : Fin n), P H u v → Comparable H u v

private def embedLeft : Embedding line2 fork3 where
  map u := if u.val == 0 then 0 else 1
  inj := by decide
  edge_iff := by decide

private def embedRight : Embedding line2 fork3 where
  map u := if u.val == 0 then 0 else 2
  inj := by decide
  edge_iff := by decide

private theorem fork3_incomparable_1_2 : ¬ Comparable fork3 1 2 := by
  intro h
  cases h with
  | inl h12 =>
    cases h12 with
    | @step _ v _ e _ =>
      have : fork3.edge 1 v = false := by
        match v with
        | ⟨0, _⟩ => rfl
        | ⟨1, _⟩ => rfl
        | ⟨2, _⟩ => rfl
      rw [this] at e
      cases e
  | inr h21 =>
    have hle := reach_le h21
    omega

/-- No persistence criterion can simultaneously satisfy direct-link survival, Only `x` and `y`
    intrinsicness, equivalence, and one-to-one uniqueness. -/
theorem no_criterion_satisfies_all_four (P : Criterion)
    (hdir : DirectLinkOnLinear P) (hint : Intrinsic P)
    (heq : EquivCriterion P) (hone : OneOneCriterion P) : False := by
  have h01 : P fork3 0 1 := hint embedLeft 0 1 hdir
  have h02 : P fork3 0 2 := hint embedRight 0 1 hdir
  have h10 : P fork3 1 0 := (heq fork3).2.1 0 1 h01
  have h12 : P fork3 1 2 := (heq fork3).2.2 1 0 2 h10 h02
  exact fork3_incomparable_1_2 (hone fork3 1 2 h12)

/-! ### The four classical criteria and their exact failure modes -/

/-- A direct continuity link with no branching out of `u` and no merging into `v`. -/
def LinearEdge {n : Nat} (H : History n) (u v : Fin n) : Prop :=
  H.edge u v = true ∧ (∀ w, H.edge u w = true → w = v) ∧ (∀ w, H.edge w v = true → w = u)

inductive LinearReach {n : Nat} (H : History n) : Fin n → Fin n → Prop where
  | refl (u : Fin n) : LinearReach H u u
  | step {u v w : Fin n} : LinearEdge H u v → LinearReach H v w → LinearReach H u w

/-- Parfit's non-branching identity criterion. -/
def NonBranching : Criterion :=
  fun H u v => LinearReach H u v ∨ LinearReach H v u

private theorem linearReach_trans {n : Nat} {H : History n} {u v w : Fin n}
    (h1 : LinearReach H u v) (h2 : LinearReach H v w) : LinearReach H u w := by
  induction h1 with
  | refl => exact h2
  | step e _ ih => exact .step e (ih h2)

private theorem linearReach_to_reach {n : Nat} {H : History n} {u v : Fin n}
    (h : LinearReach H u v) : Reach H u v := by
  induction h with
  | refl => exact .refl _
  | step e _ ih => exact .step e.1 ih

private theorem linearReach_no_fork {n : Nat} {H : History n} {u v1 v2 : Fin n}
    (h1 : LinearReach H u v1) (h2 : LinearReach H u v2) :
    LinearReach H v1 v2 ∨ LinearReach H v2 v1 := by
  induction h1 with
  | refl => exact Or.inl h2
  | step e1 h1' ih =>
    cases h2 with
    | refl => exact Or.inr (.step e1 h1')
    | step e2 h2' =>
      have hsame := e1.2.1 _ e2.1
      subst hsame
      exact ih h2'

private theorem linearReach_snoc {n : Nat} {H : History n} {u v w : Fin n}
    (h : LinearReach H u v) (e : LinearEdge H v w) : LinearReach H u w :=
  linearReach_trans h (.step e (.refl w))

private theorem linearReach_cases_last {n : Nat} {H : History n} {u v : Fin n}
    (h : LinearReach H u v) :
    u = v ∨ ∃ p, LinearReach H u p ∧ LinearEdge H p v := by
  induction h with
  | refl a => exact Or.inl rfl
  | @step a b c e hbc ih =>
    match ih with
    | Or.inl heq =>
      subst heq
      exact Or.inr ⟨a, .refl a, e⟩
    | Or.inr ⟨p, hbp, epc⟩ =>
      exact Or.inr ⟨p, .step e hbp, epc⟩

private theorem linearReach_no_merge {n : Nat} {H : History n} {u1 u2 v : Fin n}
    (h1 : LinearReach H u1 v) (h2 : LinearReach H u2 v) :
    LinearReach H u1 u2 ∨ LinearReach H u2 u1 := by
  suffices ∀ k (v : Fin n), v.val ≤ k →
      ∀ {u1 u2 : Fin n}, LinearReach H u1 v → LinearReach H u2 v →
        LinearReach H u1 u2 ∨ LinearReach H u2 u1 from
    this v.val v (Nat.le_refl _) h1 h2
  intro k
  induction k with
  | zero =>
    intro v hv u1 u2 h1 h2
    have hle1 := reach_le (linearReach_to_reach h1)
    have hle2 := reach_le (linearReach_to_reach h2)
    have e1 : u1 = v := Fin.ext (by omega)
    have e2 : u2 = v := Fin.ext (by omega)
    subst e1; subst e2
    exact Or.inl (.refl _)
  | succ k ih =>
    intro v hv u1 u2 h1 h2
    match linearReach_cases_last h1, linearReach_cases_last h2 with
    | Or.inl e1, _ => subst e1; exact Or.inr h2
    | _, Or.inl e2 => subst e2; exact Or.inl h1
    | Or.inr ⟨p1, hp1, ep1⟩, Or.inr ⟨p2, hp2, ep2⟩ =>
      have hsame : p2 = p1 := ep1.2.2 _ ep2.1
      have hlt := H.acyclic _ _ ep1.1
      exact ih p1 (by omega) hp1 (hsame ▸ hp2)

/-- Non-branching identity satisfies DirectLink, Equiv, and OneOne, but fails Intrinsic. -/
theorem nonBranching_profile :
    DirectLinkOnLinear NonBranching ∧
    EquivCriterion NonBranching ∧
    OneOneCriterion NonBranching ∧
    ¬ Intrinsic NonBranching := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine Or.inl (.step ⟨rfl, ?_, ?_⟩ (.refl 1))
    · intro w hw
      match w with
      | ⟨0, _⟩ => cases hw
      | ⟨1, _⟩ => rfl
    · intro w hw
      match w with
      | ⟨0, _⟩ => rfl
      | ⟨1, _⟩ => cases hw
  · intro n H
    refine ⟨fun x => Or.inl (.refl x), fun _ _ h => h.elim Or.inr Or.inl, ?_⟩
    intro a b c hab hbc
    cases hab with
    | inl h1 =>
      cases hbc with
      | inl h2 => exact Or.inl (linearReach_trans h1 h2)
      | inr h2 => exact linearReach_no_merge h1 h2
    | inr h1 =>
      cases hbc with
      | inl h2 => exact linearReach_no_fork h1 h2
      | inr h2 => exact Or.inr (linearReach_trans h2 h1)
  · intro n H u v h
    cases h with
    | inl h1 => exact Or.inl (linearReach_to_reach h1)
    | inr h1 => exact Or.inr (linearReach_to_reach h1)
  · intro hint
    have hdir : NonBranching line2 0 1 := by
      refine Or.inl (.step ⟨rfl, ?_, ?_⟩ (.refl 1))
      · intro w hw; match w with | ⟨0, _⟩ => cases hw | ⟨1, _⟩ => rfl
      · intro w hw; match w with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => cases hw
    have hfork : NonBranching fork3 0 1 := hint embedLeft 0 1 hdir
    cases hfork with
    | inl h01 =>
      cases h01 with
      | @step _ v _ e _ =>
        have h1 : (1 : Fin 3) = v := e.2.1 1 rfl
        have h2 : (2 : Fin 3) = v := e.2.1 2 rfl
        have h12 : (1 : Fin 3) = 2 := h1.trans h2.symm
        cases h12
    | inr h10 =>
      have hle := reach_le (linearReach_to_reach h10)
      omega

/-- Relation R (directed reachability) satisfies DirectLink, Intrinsic, and OneOne, but fails Equiv. -/
theorem reach_profile :
    DirectLinkOnLinear (fun H u v => Reach H u v) ∧
    Intrinsic (fun H u v => Reach H u v) ∧
    OneOneCriterion (fun H u v => Reach H u v) ∧
    ¬ EquivCriterion (fun H u v => Reach H u v) := by
  refine ⟨.step rfl (.refl 1), ?_, fun _ _ _ h => Or.inl h, ?_⟩
  · intro n m H1 H2 f u v h
    induction h with
    | refl => exact .refl _
    | step e _ ih => exact .step (by rw [f.edge_iff]; exact e) ih
  · intro heq
    have h10 : Reach line2 1 0 := (heq line2).2.1 0 1 (.step rfl (.refl 1))
    have hle := reach_le h10
    omega

/-- Lewisian worm co-membership satisfies DirectLink, Intrinsic, and OneOne (plus symmetry),
    but fails Equiv (transitivity breaks at forks/merges). -/
theorem inSameWorm_profile :
    DirectLinkOnLinear InSameWorm ∧
    Intrinsic InSameWorm ∧
    OneOneCriterion InSameWorm ∧
    ¬ EquivCriterion InSameWorm := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact (inSameWorm_iff_comparable line2 0 1).mpr (Or.inl (.step rfl (.refl 1)))
  · intro n m H1 H2 f u v h
    rw [inSameWorm_iff_comparable] at h ⊢
    have mapReach : ∀ a b, Reach H1 a b → Reach H2 (f.map a) (f.map b) := by
      intro a b hr
      induction hr with
      | refl => exact .refl _
      | step e _ ih => exact .step (by rw [f.edge_iff]; exact e) ih
    exact h.elim (fun h1 => Or.inl (mapReach u v h1)) (fun h2 => Or.inr (mapReach v u h2))
  · intro n H u v h
    exact (inSameWorm_iff_comparable H u v).mp h
  · intro heq
    have h10 : InSameWorm fork3 1 0 :=
      (inSameWorm_iff_comparable fork3 1 0).mpr (Or.inr (.step rfl (.refl 1)))
    have h02 : InSameWorm fork3 0 2 :=
      (inSameWorm_iff_comparable fork3 0 2).mpr (Or.inl (.step rfl (.refl 2)))
    have h12 : InSameWorm fork3 1 2 := (heq fork3).2.2 1 0 2 h10 h02
    exact fork3_incomparable_1_2 ((inSameWorm_iff_comparable fork3 1 2).mp h12)

/-- Undirected connected-component closure. -/
inductive Connected {n : Nat} (H : History n) : Fin n → Fin n → Prop where
  | refl (u : Fin n) : Connected H u u
  | fwd {u v w : Fin n} : H.edge u v = true → Connected H v w → Connected H u w
  | bwd {u v w : Fin n} : H.edge v u = true → Connected H v w → Connected H u w

theorem connected_fails_oneOne : ¬ OneOneCriterion Connected := by
  intro hone
  have h12 : Connected fork3 1 2 := .bwd (v := 0) rfl (.fwd rfl (.refl 2))
  exact fork3_incomparable_1_2 (hone fork3 1 2 h12)

/-- Witness that out-degree > 1 does not by itself break equivalence of `InSameWorm`:
    in `shortcutTriangle` (`0 → 1 → 2` plus `0 → 2`), stage `0` has two distinct outgoing edges,
    yet `InSameWorm` is still an equivalence relation. -/
theorem shortcutTriangle_equiv_despite_degree_two :
    shortcutTriangle.edge 0 1 = true ∧
    shortcutTriangle.edge 0 2 = true ∧
    IsEquiv (InSameWorm shortcutTriangle) := by
  refine ⟨rfl, rfl, ?_⟩
  rw [inSameWorm_equiv_iff_no_fission_or_fusion]
  have allComp : ∀ a b : Fin 3, Comparable shortcutTriangle a b := by
    intro a b
    match a, b with
    | ⟨0, _⟩, ⟨0, _⟩ => exact Or.inl (.refl _)
    | ⟨0, _⟩, ⟨1, _⟩ => exact Or.inl (.step rfl (.refl _))
    | ⟨0, _⟩, ⟨2, _⟩ => exact Or.inl (.step rfl (.refl _))
    | ⟨1, _⟩, ⟨0, _⟩ => exact Or.inr (.step rfl (.refl _))
    | ⟨1, _⟩, ⟨1, _⟩ => exact Or.inl (.refl _)
    | ⟨1, _⟩, ⟨2, _⟩ => exact Or.inl (.step rfl (.refl _))
    | ⟨2, _⟩, ⟨0, _⟩ => exact Or.inr (.step rfl (.refl _))
    | ⟨2, _⟩, ⟨1, _⟩ => exact Or.inr (.step rfl (.refl _))
    | ⟨2, _⟩, ⟨2, _⟩ => exact Or.inl (.refl _)
  exact ⟨fun _ v1 v2 _ _ => allComp v1 v2, fun u1 u2 _ _ _ => allComp u1 u2⟩

#print axioms inSameWorm_iff_comparable
#print axioms inSameWorm_equiv_iff_no_fission_or_fusion
#print axioms no_criterion_satisfies_all_four
#print axioms nonBranching_profile
#print axioms reach_profile
#print axioms inSameWorm_profile
#print axioms connected_fails_oneOne
#print axioms shortcutTriangle_equiv_despite_degree_two

end Parfit.P1.BranchingIdentity
