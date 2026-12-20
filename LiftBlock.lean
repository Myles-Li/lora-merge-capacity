import Capacity
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# From a feasible block lift to actual fits

I indexes output coordinates, J input coordinates, S calibration columns,
L layers and Fin k tasks. In the final theorems M denotes the off-diagonal
block. A is the fitted update, which need not coincide with M.

Theorems `weighted` and `weighted_per_layer` prove the lift-to-test direction
of Proposition 2. Theorem `shared` gives one fit for all tasks at the larger
budget. The existence of a lift from the universal test is outside this file.
-/
open Matrix Finset
namespace LiftBlock
noncomputable section
variable {I J : Type} [Fintype I] [Fintype J]

/-- Quadratic-form condition on the real block [P M; Mᵀ W]. -/
def BlockNN (P : Matrix I I ℝ) (M : Matrix I J ℝ) (W : Matrix J J ℝ) :=
  ∀ (x : I → ℝ) (y : J → ℝ),
    0 ≤ x ⬝ᵥ (P *ᵥ x) + 2 * (x ⬝ᵥ (M *ᵥ y)) + y ⬝ᵥ (W *ᵥ y)
variable {P : Matrix I I ℝ} {M : Matrix I J ℝ} {W : Matrix J J ℝ}

theorem scalar_kernel (b w : ℝ) (h : ∀ t : ℝ, 0 ≤ 2 * (t * b) + w) : b = 0 := by
  by_contra hb
  have ht := h (-(w + 1) / (2 * b))
  have he : 2 * (-(w + 1) / (2 * b) * b) = -(w + 1) := by field_simp
  rw [he] at ht
  linarith

theorem kernel_pair (h : BlockNN P M W) {x : I → ℝ} (hx : P *ᵥ x = 0)
    (y : J → ℝ) : x ⬝ᵥ (M *ᵥ y) = 0 := by
  apply scalar_kernel _ (y ⬝ᵥ (W *ᵥ y))
  intro t
  simpa only [Matrix.mulVec_smul, hx, smul_zero, dotProduct_zero, zero_add,
    smul_dotProduct, smul_eq_mul] using h (t • x) y

/-- The block quadratic inequality suffices for ker P ⊆ ker Mᵀ. -/
theorem kernel_inclusion (h : BlockNN P M W) {x : I → ℝ}
    (hx : P *ᵥ x = 0) : Mᵀ *ᵥ x = 0 := by
  classical
  funext j
  have hp := kernel_pair h hx (Pi.single j 1)
  rw [dotProduct_mulVec, ← mulVec_transpose] at hp
  simpa using hp

theorem residual (h : BlockNN P M W) (v : I → ℝ) (y : J → ℝ)
    (hv : P *ᵥ v = M *ᵥ y) :
    v ⬝ᵥ (P *ᵥ v) ≤ y ⬝ᵥ (W *ᵥ y) := by
  have ht := h (-v) y
  rw [Matrix.mulVec_neg, neg_dotProduct, dotProduct_neg, neg_dotProduct, hv] at ht
  rw [hv]
  linarith

theorem schur (h : BlockNN P M W) (V : Matrix I J ℝ) (hv : P * V = M)
    (y : J → ℝ) : y ⬝ᵥ ((Vᵀ * P * V) *ᵥ y) ≤ y ⬝ᵥ (W *ᵥ y) := by
  have hr := residual h (V *ᵥ y) y (by rw [mulVec_mulVec, hv])
  rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, dotProduct_mulVec,
    vecMul_transpose, ← Matrix.mulVec_mulVec]
  exact hr

theorem from_psd (h : (Matrix.fromBlocks P M Mᵀ W).PosSemidef) :
    BlockNN P M W := by
  intro x y
  have hp := h.dotProduct_mulVec_nonneg (Sum.elim x y)
  rw [star_trivial, Matrix.fromBlocks_mulVec] at hp
  change 0 ≤ Sum.elim x y ⬝ᵥ Sum.elim (P *ᵥ x + M *ᵥ y) (Mᵀ *ᵥ x + W *ᵥ y) at hp
  rw [sumElim_dotProduct_sumElim, dotProduct_add, dotProduct_add, mulVec_transpose,
    dotProduct_comm y (x ᵥ* M), ← dotProduct_mulVec] at hp
  linarith

/-- Row-span argument. Symmetry turns a row combination into P times a column. -/
theorem factor (h : BlockNN P M W) (sym : Pᵀ = P) :
    ∃ V : Matrix I J ℝ, P * V = M := by
  classical
  let L : I → (I → ℝ) →ₗ[ℝ] ℝ := fun i => (LinearMap.proj i).comp P.mulVecLin
  let K : J → (I → ℝ) →ₗ[ℝ] ℝ := fun j => (LinearMap.proj j).comp Mᵀ.mulVecLin
  have spanL (j : J) : (⨅ i, LinearMap.ker (L i)) ≤ LinearMap.ker (K j) := by
    intro x hx
    have hx0 : P *ᵥ x = 0 := by
      funext i
      exact (Submodule.mem_iInf _).mp hx i
    exact congrFun (kernel_inclusion h hx0) j
  choose c hc using fun j => (Submodule.mem_span_range_iff_exists_fun ℝ).mp
    (mem_span_of_iInf_ker_le_ker (spanL j))
  refine ⟨Matrix.of (fun i j => c j i), ?_⟩
  ext i j
  have hu := LinearMap.congr_fun (hc j) (Pi.single i 1)
  simp only [LinearMap.sum_apply, LinearMap.smul_apply, smul_eq_mul, L, K,
    LinearMap.comp_apply, LinearMap.proj_apply, Matrix.mulVecLin_apply,
    Matrix.mulVec_single_one, Matrix.col_apply, Matrix.transpose_apply] at hu
  have he (k : I) : P k i = P i k := congrArg (fun T : Matrix I I ℝ => T i k) sym
  simpa only [Matrix.mul_apply, Matrix.of_apply, he, mul_comm] using hu

/-- A single factor for all inputs, including when P is singular. -/
theorem factor_schur (h : (Matrix.fromBlocks P M Mᵀ W).PosSemidef) (sym : Pᵀ = P) :
    ∃ V : Matrix I J ℝ, P * V = M ∧
      ∀ y : J → ℝ, y ⬝ᵥ ((Vᵀ * P * V) *ᵥ y) ≤ y ⬝ᵥ (W *ᵥ y) := by
  obtain ⟨V, he⟩ := factor (from_psd h) sym
  exact ⟨V, he, schur (from_psd h) V he⟩

omit [Fintype I] [Fintype J] in
theorem output_psd (h : (Matrix.fromBlocks P M Mᵀ W).PosSemidef) :
    P.PosSemidef := h.submatrix (Sum.inl : I → I ⊕ J)

variable [DecidableEq I]

/-- Both the box and the cost of the directions follow from the contraction. -/
theorem spectral (hp : P.PosSemidef) (hc : (1 - P).PosSemidef) :
    ∃ (U : Matrix I I ℝ) (q : I → ℝ), Uᵀ * U = 1 ∧ U * Uᵀ = 1 ∧
      (∀ i, 0 ≤ q i) ∧ (∀ i, q i ≤ 1) ∧ (∑ i, q i) = P.trace ∧
      P = U * diagonal q * Uᵀ := by
  let h := hp.isHermitian
  let U : Matrix I I ℝ := h.eigenvectorUnitary
  let q := h.eigenvalues
  have l : Uᵀ * U = 1 := by
    simpa [U, star_eq_conjTranspose] using h.eigenvectorUnitary.property.1
  have r : U * Uᵀ = 1 := by
    simpa [U, star_eq_conjTranspose] using h.eigenvectorUnitary.property.2
  have hd : P = U * diagonal q * Uᵀ := by
    simpa [Unitary.conjStarAlgAut_apply, star_eq_conjTranspose, U, q, Function.comp_def]
      using h.spectral_theorem
  refine ⟨U, q, l, r, hp.eigenvalues_nonneg, ?_, ?_, hd⟩
  · intro i
    have eq : Uᵀ * (1 - P) * U = 1 - diagonal q := by
      rw [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, l, hd, ← Matrix.mul_assoc,
        ← Matrix.mul_assoc, l, Matrix.one_mul, Matrix.mul_assoc, l, Matrix.mul_one]
    have pos : (1 - diagonal q).PosSemidef := by
      rw [← eq]
      simpa using hc.conjTranspose_mul_mul_same U
    simpa using (pos.diag_nonneg (i := i))
  · simpa [q] using h.trace_eq_sum_eigenvalues.symm

theorem rotated {U : Matrix I I ℝ} {q : I → ℝ}
    (hd : P = U * diagonal q * Uᵀ) (x z : I → ℝ) :
    x ⬝ᵥ (P *ᵥ z) = ∑ i, (Uᵀ *ᵥ x) i * (q i * (Uᵀ *ᵥ z) i) := by
  rw [hd, Matrix.mul_assoc, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose,
    ← mulVec_mulVec]
  simp only [dotProduct, mulVec_diagonal]

variable {S : Type} [Fintype S]

theorem gram (X : Matrix J S ℝ) (Z : Matrix J J ℝ) :
    ((X * Xᵀ)ᵀ * Z).trace = ∑ j, X.col j ⬝ᵥ (Z *ᵥ X.col j) := by
  rw [transpose_mul, transpose_transpose, trace_mul_cycle, trace_mul_cycle, Matrix.mul_assoc]
  rfl

/-- One calibration column. The Schur inequality only needs to hold on inputs. -/
theorem sample {U : Matrix I I ℝ} {q : I → ℝ} {V : Matrix I J ℝ}
    (inv : U * Uᵀ = 1) (hd : P = U * diagonal q * Uᵀ) (hv : P * V = M)
    (hs : ∀ y : J → ℝ, y ⬝ᵥ ((Vᵀ * P * V) *ᵥ y) ≤ y ⬝ᵥ (W *ᵥ y))
    (D : Matrix I J ℝ) (y : J → ℝ) :
    (∑ i, ((1 - q i) * ((Uᵀ *ᵥ (D *ᵥ y)) i)^2 +
      q i * ((Uᵀ *ᵥ (V *ᵥ y)) i - (Uᵀ *ᵥ (D *ᵥ y)) i)^2)) ≤
    y ⬝ᵥ ((W - Mᵀ * D - Dᵀ * M + Dᵀ * D) *ᵥ y) := by
  have cross (A B : Matrix I J ℝ) :
      y ⬝ᵥ ((Aᵀ * B) *ᵥ y) = (A *ᵥ y) ⬝ᵥ (B *ᵥ y) := by
    rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  have sq (x : I → ℝ) : x ⬝ᵥ x = ∑ i, ((Uᵀ *ᵥ x) i)^2 := by
    have e := rotated (P := 1) (U := U) (q := fun _ => 1)
      (by simpa using inv.symm) x x
    simpa [pow_two] using e
  have hr := hs y
  rw [Matrix.mul_assoc, cross, ← mulVec_mulVec, rotated hd] at hr
  rw [add_mulVec, sub_mulVec, sub_mulVec, dotProduct_add, dotProduct_sub,
    dotProduct_sub, cross, cross, cross, dotProduct_comm (M *ᵥ y), ← hv,
    ← mulVec_mulVec, rotated hd, sq]
  refine le_trans (le_of_eq ?_) (add_le_add (sub_le_sub (sub_le_sub hr le_rfl) le_rfl) le_rfl)
  rw [← sum_sub_distrib, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

/-- Paper loss for one task and layer, with G = X Xᵀ. -/
def lifted (M : Matrix I J ℝ) (W : Matrix J J ℝ) (D : Matrix I J ℝ) (X : Matrix J S ℝ) : ℝ :=
  ((X * Xᵀ)ᵀ * (W - Mᵀ * D - Dᵀ * M + Dᵀ * D)).trace

theorem layer {U : Matrix I I ℝ} {q : I → ℝ} {V : Matrix I J ℝ}
    (inv : U * Uᵀ = 1) (hd : P = U * diagonal q * Uᵀ) (hv : P * V = M)
    (hs : ∀ y : J → ℝ, y ⬝ᵥ ((Vᵀ * P * V) *ᵥ y) ≤ y ⬝ᵥ (W *ᵥ y))
    (D : Matrix I J ℝ) (X : Matrix J S ℝ) :
    (∑ i, ∑ j, ((1 - q i) * ((Uᵀ * D * X) i j)^2 +
      q i * ((Uᵀ * V * X) i j - (Uᵀ * D * X) i j)^2)) ≤ lifted M W D X := by
  rw [lifted, gram, sum_comm, Matrix.mul_assoc, Matrix.mul_assoc]
  exact sum_le_sum fun j _ => sample inv hd hv hs D (X.col j)

variable {L : Type} [Fintype L] {k : ℕ}
    (P : L → Matrix I I ℝ) (M : L → Matrix I J ℝ) (W : L → Matrix J J ℝ)
    (D : Fin k → L → Matrix I J ℝ) (X : Fin k → L → Matrix J S ℝ)
    (s : Fin k → ℝ) (b : ℕ)
    (block : ∀ l, (fromBlocks (P l) (M l) (M l)ᵀ (W l)).PosSemidef)
    (cap : ∀ l, (1 - P l).PosSemidef)
    (cost : ∑ l, (P l).trace ≤ (b : ℝ))
    (feas : ∀ r, (∑ l, lifted (M l) (W l) (D r l) (X r l)) ≤ s r)

include block cap cost feas in
/-- One frame and one factor per layer, chosen before any task or weighting. -/
theorem directions :
    ∃ (q : L × I → ℝ) (U : L → Matrix I I ℝ) (V : L → Matrix I J ℝ),
      q ∈ Set.Icc (0 : L × I → ℝ) 1 ∧ (∑ i, q i) ≤ (b : ℝ) ∧
      (∀ l, (U l)ᵀ * U l = 1) ∧ (∀ l, U l * (U l)ᵀ = 1) ∧
      ∀ r, (∑ l, ∑ i, ∑ j,
        ((1-q (l,i))*(((U l)ᵀ * D r l * X r l) i j)^2 + q (l,i) *
        (((U l)ᵀ * V l * X r l) i j - ((U l)ᵀ * D r l * X r l) i j)^2)) ≤ s r := by
  have hp := fun l => output_psd (block l)
  have sym (l : L) : (P l)ᵀ = P l := by
    simpa [Matrix.IsHermitian] using (hp l).isHermitian
  choose V hv hs using fun l => factor_schur (block l) (sym l)
  choose U q hU inv lo hi tr hd using fun l => spectral (hp l) (cap l)
  refine ⟨fun i => q i.1 i.2, U, V, ⟨fun i => lo _ _, fun i => hi _ _⟩, ?_, hU, inv, ?_⟩
  · rw [Fintype.sum_prod_type]
    simpa only [tr] using cost
  · intro r
    exact le_trans (sum_le_sum fun l _ => layer (inv l) (hd l) (hv l) (hs l)
      (D r l) (X r l)) (feas r)

include block cap cost feas in
/-- The upper bound of Theorem 3 from a given lift at integer budget b.
No minimality or knowledge of the weighted-test budget is assumed. -/
theorem shared (hk : 0 < k) :
    ∃ A : L → Matrix I J ℝ, (∑ l, (A l).rank) ≤ b+k-1 ∧
      ∀ r, (∑ l, ∑ i, ∑ j, (((A l - D r l) * X r l) i j)^2) ≤ s r := by
  obtain ⟨q, U, V, box, c, orth, inv, f⟩ :=
    directions P M W D X s b block cap cost feas
  exact Capacity.inOriginalBasis q b hk box c U orth inv D V X s f

omit [DecidableEq I] in
/-- Move the task sum outside a stack of weighted calibration columns. -/
theorem stack (p : Fin k → ℝ) (f : Fin k → L → I → S → ℝ) :
    (∑ i : L × I, ∑ j : Fin k × S, p j.1 * f j.1 i.1 i.2 j.2) =
    ∑ r, p r * ∑ l, ∑ i, ∑ j, f r l i j := by
  rw [sum_comm, Fintype.sum_prod_type]
  apply sum_congr rfl
  intro r _
  simp only [Fintype.sum_prod_type, ← mul_sum]
  rw [sum_comm]
  simp_rw [sum_comm (s := univ (α := S)) (t := univ (α := I))]

include block cap cost feas in
/-- Lift to weighted test in Proposition 2 (total budget). Compress just one
weighted loss. Nonnegative weights need not sum to one and may vanish. -/
theorem weighted (p : Fin k → ℝ) (hp : ∀ r, 0 ≤ p r) :
    ∃ A : L → Matrix I J ℝ, (∑ l, (A l).rank) ≤ b ∧
      (∑ r, p r * ((∑ l, ∑ i, ∑ j, (((A l - D r l) * X r l) i j)^2) - s r)) ≤ 0 := by
  classical
  obtain ⟨q, U, V, box, c, orth, inv, f⟩ :=
    directions P M W D X s b block cap cost feas
  let a := fun r l i j => ((U l)ᵀ * D r l * X r l) i j
  let v := fun r l i j => ((U l)ᵀ * V l * X r l) i j
  let scale := fun (z : Fin k → L → I → S → ℝ) (_ : Fin 1) (i : L × I) (j : Fin k × S) =>
    Real.sqrt (p j.1) * z j.1 i.1 i.2 j.2
  have diff (r : Fin k) (x y : ℝ) :
      (Real.sqrt (p r) * x - Real.sqrt (p r) * y)^2 = p r * (x-y)^2 := by
    rw [← mul_sub, mul_pow, Real.sq_sqrt (hp r)]
  obtain ⟨w, hw, he⟩ := Capacity.bridge q b (by decide : 0 < 1) box c
    (scale a) (scale v) (fun _ => ∑ r, p r * s r) (by
      intro _
      refine le_trans (le_of_eq ?_) (sum_le_sum fun r _ => mul_le_mul_of_nonneg_left (f r) (hp r))
      rw [← stack p (fun r l i j => (1-q (l,i))*(a r l i j)^2 +
        q (l,i)*(v r l i j - a r l i j)^2)]
      apply sum_congr rfl
      intro i _
      apply sum_congr rfl
      intro j _
      unfold scale
      rw [diff, mul_pow, Real.sq_sqrt (hp _)]
      ring)
  let Z := fun l => diagonal (fun i => w (l,i)) * ((U l)ᵀ * V l)
  refine ⟨fun l => U l * Z l, ?_, ?_⟩
  · simp only [Nat.add_sub_cancel, card_filter, Fintype.sum_prod_type] at hw
    apply le_trans _ hw
    apply sum_le_sum
    intro l _
    refine le_trans (rank_mul_le_right _ _) (le_trans (rank_mul_le_left _ _) ?_)
    rw [rank_diagonal, Fintype.card_subtype, card_filter]
  · have eq (r : Fin k) (l : L) :
        (∑ i, ∑ j, (((U l * Z l - D r l) * X r l) i j)^2) =
        ∑ i, ∑ j, (w (l,i) * v r l i j - a r l i j)^2 := by
      have e := Capacity.isometry (U l) (orth l) ((Z l - (U l)ᵀ * D r l) * X r l)
      rw [← Matrix.mul_assoc, Matrix.mul_sub,
        ← Matrix.mul_assoc (U l) (U l)ᵀ (D r l), inv, Matrix.one_mul] at e
      rw [e, Matrix.sub_mul]
      simp only [Z, Matrix.mul_assoc, Matrix.sub_apply, Matrix.diagonal_mul, a, v]
    simp_rw [eq, mul_sub]
    rw [sum_sub_distrib, sub_nonpos]
    refine le_trans (le_of_eq ?_) (he 0)
    rw [← stack p (fun r l i j => (w (l,i) * v r l i j - a r l i j)^2)]
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    unfold scale
    rw [mul_left_comm (w i), diff]

include block cap feas in
/-- With separate integer caps the converse applies independently in each
layer. A single weight vector is fixed for the whole collection of layers. -/
theorem weighted_per_layer (d : L → ℕ) (traceCap : ∀ l, (P l).trace ≤ (d l : ℝ))
    (p : Fin k → ℝ) (hp : ∀ r, 0 ≤ p r) :
    ∃ A : L → Matrix I J ℝ, (∀ l, (A l).rank ≤ d l) ∧
      (∑ r, p r * ((∑ l, ∑ i, ∑ j, (((A l - D r l) * X r l) i j)^2) - s r)) ≤ 0 := by
  let h := fun r l => lifted (M l) (W l) (D r l) (X r l)
  have single (l : L) : ∃ A : Matrix I J ℝ, A.rank ≤ d l ∧
      (∑ r, p r * ((∑ i, ∑ j, (((A - D r l) * X r l) i j)^2) - h r l)) ≤ 0 := by
    obtain ⟨A, rank, loss⟩ := weighted (L := Unit) (fun _ => P l) (fun _ => M l)
      (fun _ => W l) (fun r _ => D r l) (fun r _ => X r l) (fun r => h r l) (d l)
      (fun _ => block l) (fun _ => cap l) (by simpa using traceCap l)
      (by intro r; simp [h]) p hp
    exact ⟨A (), by simpa using rank, by simpa using loss⟩
  choose A rank loss using single
  refine ⟨A, rank, ?_⟩
  calc
    _ ≤ ∑ r, p r * ((∑ l, ∑ i, ∑ j, (((A l - D r l) * X r l) i j)^2) - ∑ l, h r l) :=
      sum_le_sum fun r _ => mul_le_mul_of_nonneg_left (sub_le_sub_left (feas r) _) (hp r)
    _ ≤ 0 := by
      simp_rw [← sum_sub_distrib, mul_sum]
      rw [sum_comm]
      exact sum_nonpos fun l _ => loss l

#print axioms scalar_kernel
#print axioms kernel_pair
#print axioms kernel_inclusion
#print axioms residual
#print axioms schur
#print axioms from_psd
#print axioms factor
#print axioms factor_schur
#print axioms output_psd
#print axioms spectral
#print axioms rotated
#print axioms gram
#print axioms sample
#print axioms layer
#print axioms directions
#print axioms shared
#print axioms stack
#print axioms weighted
#print axioms weighted_per_layer
end
end LiftBlock
