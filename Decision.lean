import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Tactic.FieldSimp
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Rank-constrained quadratic certificates for additive classifiers. -/
open Matrix Finset
noncomputable section
namespace Decision
variable {I J : Type} [Fintype I] [Fintype J]

def energy (G : Matrix J J ℝ) (M : Matrix I J ℝ) := (M * G * Mᵀ).trace
def pair (X Y : Matrix I J ℝ) := (X * Yᵀ).trace

theorem congr_nonneg (P : Matrix I J ℝ) {R : Matrix J J ℝ} (h : R.PosSemidef) :
    0 ≤ (P * R * Pᵀ).trace := by
  simpa using (h.mul_mul_conjTranspose_same P).trace_nonneg

/-- Use the support projection of M Mᵀ. Empty and singular cases are allowed. -/
theorem projector [DecidableEq I] (M : Matrix I J ℝ) :
    ∃ Q : Matrix I I ℝ, Qᵀ = Q ∧ Q * Q = Q ∧ Q * M = M ∧ Q.trace ≤ (M.rank : ℝ) := by
  classical
  have h : (M * Mᵀ).IsHermitian := by simp [IsHermitian]
  let U : Matrix I I ℝ := h.eigenvectorUnitary
  let q := h.eigenvalues
  have l : Uᵀ * U = 1 := by
    simpa [U, star_eq_conjTranspose] using h.eigenvectorUnitary.property.1
  have hd : M * Mᵀ = U * diagonal q * Uᵀ := by
    simpa [Unitary.conjStarAlgAut_apply, star_eq_conjTranspose, U, q, Function.comp_def]
      using h.spectral_theorem
  let d := fun i => if q i ≠ 0 then (1 : ℝ) else 0
  let Q := U * diagonal d * Uᵀ
  have mul (a : I → ℝ) :
      Q * (U * diagonal a * Uᵀ) = U * diagonal (fun i => d i * a i) * Uᵀ := by
    unfold Q
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, Matrix.mul_assoc (U * diagonal d) Uᵀ U,
      l, Matrix.mul_one, Matrix.mul_assoc U (diagonal d), diagonal_mul_diagonal]
  have fix : Q * (M * Mᵀ) = M * Mᵀ := by
    rw [hd, mul]
    have e : (fun i => d i * q i) = q := by
      funext i
      by_cases a : q i = 0 <;> simp [d,a]
    rw [e]
  refine ⟨Q, ?_, ?_, ?_, ?_⟩
  · simp [Q, Matrix.mul_assoc]
  · have e : (fun i => d i * d i) = d := by
      funext i
      by_cases a : q i = 0 <;> simp [d,a]
    simpa only [e] using mul d
  · apply sub_eq_zero.mp
    apply trace_mul_conjTranspose_self_eq_zero_iff.mp
    have hz : (Q*M - M) * Mᵀ = 0 := by
      rw [Matrix.sub_mul, Matrix.mul_assoc, fix, sub_self]
    simp only [conjTranspose_eq_transpose_of_trivial, transpose_sub, transpose_mul,
      Matrix.mul_sub, ← Matrix.mul_assoc, hz, Matrix.zero_mul, sub_zero, trace_zero]
  · have diag : diagonal q = Uᵀ * (M * Mᵀ) * U := by
      rw [hd, ← Matrix.mul_assoc, ← Matrix.mul_assoc, l, Matrix.one_mul,
        Matrix.mul_assoc, l, Matrix.mul_one]
    have rk : (diagonal q).rank ≤ M.rank := by
      rw [diag]
      exact (rank_mul_le_left _ _).trans ((rank_mul_le_right _ _).trans (rank_mul_le_left _ _))
    rw [rank_diagonal, Fintype.card_subtype] at rk
    unfold Q
    rw [trace_mul_cycle, l, Matrix.one_mul, trace_diagonal]
    simpa [d, card_filter] using (Nat.cast_le (α := ℝ)).mpr rk

/-- A rational block test gives a lower bound on a rank-restricted quadratic. -/
theorem rank_bound [DecidableEq I] (M Jt : Matrix I J ℝ)
    (G : Matrix J J ℝ) (R : Matrix I I ℝ) (a : ℝ) (r : ℕ)
    (hr : M.rank ≤ r) (ha : 0 ≤ a) (hR : R.PosSemidef)
    (hb : (fromBlocks (R + a • (1 : Matrix I I ℝ)) Jt Jtᵀ G).PosSemidef) :
    0 ≤ R.trace + a * (r : ℝ) - 2 * pair Jt M + energy G M := by
  obtain ⟨Q, sy, sq, fix, tr⟩ := projector M
  have e : Mᵀ * Q = Mᵀ := by simpa only [transpose_mul, sy] using congrArg transpose fix
  have rt : (Q * R * Q).trace ≤ R.trace := by
    have h := congr_nonneg (1 - Q) hR
    rw [transpose_sub, transpose_one, sy, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub,
      Matrix.mul_one, Matrix.sub_mul, trace_sub, trace_sub, trace_sub,
      trace_mul_cycle, sq, trace_mul_comm R Q] at h
    rw [trace_mul_cycle, sq]
    linarith
  have q1 : (M * Jtᵀ * Q).trace = pair Jt M := by
    rw [trace_mul_cycle, fix, ← trace_transpose, transpose_mul, transpose_transpose]
    rfl
  have q2 : (Q * Jt * Mᵀ).trace = pair Jt M := by
    rw [trace_mul_cycle, e, trace_mul_comm]
    rfl
  have h := congr_nonneg (fromCols Q (-M)) hb
  rw [transpose_fromCols, sy, transpose_neg, fromCols_mul_fromBlocks,
    fromCols_mul_fromRows] at h
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.neg_mul, Matrix.mul_neg,
    Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, sq, trace_add, trace_neg,
    trace_smul, smul_eq_mul, q1, q2] at h
  have t := mul_le_mul_of_nonneg_left (tr.trans (Nat.cast_le.mpr hr)) ha
  unfold energy
  linarith

theorem expand (M D : Matrix I J ℝ) (G : Matrix J J ℝ) (sym : Gᵀ = G) :
    energy G (M - D) = energy G M - 2 * pair (D * G) M + energy G D := by
  have e : (M * G * Dᵀ).trace = (D * G * Mᵀ).trace := by
    rw [← trace_transpose, transpose_mul, transpose_mul, transpose_transpose,
      sym, Matrix.mul_assoc]
  simp only [energy, pair, transpose_sub, Matrix.sub_mul, Matrix.mul_sub, trace_sub, e]
  ring

variable {T L : Type} [Fintype T] [Fintype L]

theorem weighted (p : T → ℝ) (D : T → Matrix I J ℝ) (G : T → Matrix J J ℝ)
    (M : Matrix I J ℝ) (sym : ∀ t, (G t)ᵀ = G t) :
    ∑ t, p t * energy (G t) (M - D t) =
    energy (∑ t, p t • G t) M - 2 * pair (∑ t, p t • (D t * G t)) M +
    ∑ t, p t * energy (G t) (D t) := by
  simp_rw [fun t => expand M (D t) (G t) (sym t)]
  simp only [energy, pair, Matrix.mul_sum,
    Matrix.sum_mul, Matrix.mul_smul, Matrix.smul_mul, trace_sum, trace_smul,
    smul_eq_mul, Finset.mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro t _
  ring

theorem layer [DecidableEq I] (p : T → ℝ) (D : T → Matrix I J ℝ)
    (G : T → Matrix J J ℝ) (M C : Matrix I J ℝ) (H : Matrix J J ℝ)
    (R : Matrix I I ℝ) (a : ℝ) (r : ℕ)
    (sym : ∀ t, (G t)ᵀ = G t) (sH : Hᵀ = H)
    (hr : M.rank ≤ r) (ha : 0 ≤ a) (hR : R.PosSemidef)
    (hb : let B := (∑ t, p t • (D t * G t)) - C * H
          (fromBlocks (R + a • (1 : Matrix I I ℝ)) B Bᵀ
            ((∑ t, p t • G t) - H)).PosSemidef) :
    energy H (M - C) ≤ (∑ t, p t * energy (G t) (M - D t)) +
      (R.trace + a * (r : ℝ) + energy H C - ∑ t, p t * energy (G t) (D t)) := by
  have e := rank_bound M _ _ R a r hr ha hR hb
  rw [weighted p D G M sym, expand M C H sH]
  simp only [energy, pair, Matrix.mul_sub, Matrix.sub_mul, trace_sub] at e ⊢
  linarith

/-- A single rank allocation. If the right side is negative, no such fit exists. -/
theorem enclosure [DecidableEq I] (p s : T → ℝ)
    (D : T → L → Matrix I J ℝ) (G : T → L → Matrix J J ℝ)
    (M C : L → Matrix I J ℝ) (H : L → Matrix J J ℝ)
    (R : L → Matrix I I ℝ) (a : L → ℝ) (r : L → ℕ)
    (hp : ∀ t, 0 ≤ p t) (sym : ∀ t l, (G t l)ᵀ = G t l)
    (hH : ∀ l, (H l).PosSemidef)
    (hr : ∀ l, (M l).rank ≤ r l) (ha : ∀ l, 0 ≤ a l) (hR : ∀ l, (R l).PosSemidef)
    (hb : ∀ l, let B := (∑ t, p t • (D t l * G t l)) - C l * H l
               (fromBlocks (R l + a l • (1 : Matrix I I ℝ)) B Bᵀ
                 ((∑ t, p t • G t l) - H l)).PosSemidef)
    (feas : ∀ t, (∑ l, energy (G t l) (M l - D t l)) ≤ s t) :
    (∑ l, energy (H l) (M l - C l)) ≤ (∑ t, p t * s t) +
      ∑ l, ((R l).trace + a l * (r l : ℝ) + energy (H l) (C l) -
        ∑ t, p t * energy (G t l) (D t l)) := by
  have h := sum_le_sum (s := univ) fun l _ =>
    layer p (fun t => D t l) (fun t => G t l) (M l) (C l) (H l) (R l) (a l) (r l)
      (fun t => sym t l) (by simpa [IsHermitian] using (hH l).isHermitian)
      (hr l) (ha l) (hR l) (hb l)
  rw [sum_add_distrib, sum_comm] at h
  refine h.trans (add_le_add ?_ le_rfl)
  apply sum_le_sum
  intro t _
  rw [← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (feas t) (hp t)

theorem nonnegative (A : L → Matrix I J ℝ) (H : L → Matrix J J ℝ)
    (h : ∀ l, (H l).PosSemidef) :
    0 ≤ ∑ l, energy (H l) (A l) := sum_nonneg fun l _ => congr_nonneg _ (h l)

theorem row_sum (A : Matrix I J ℝ) (H : Matrix J J ℝ) :
    energy H A = ∑ i, A i ⬝ᵥ (H *ᵥ A i) := by
  rw [energy, Matrix.mul_assoc]
  rfl

theorem square (H : Matrix J J ℝ) (hp : H.PosSemidef)
    (u y : J → ℝ) (t : ℝ) :
    0 ≤ u ⬝ᵥ (H *ᵥ u) - 2*t*(u ⬝ᵥ (H *ᵥ y)) + t^2*(y ⬝ᵥ (H *ᵥ y)) := by
  have eq : Hᵀ = H := by simpa [IsHermitian] using hp.isHermitian
  have cross : y ⬝ᵥ (H *ᵥ u) = u ⬝ᵥ (H *ᵥ y) := by
    rw [dotProduct_mulVec, ← mulVec_transpose, eq, dotProduct_comm]
  have e := hp.dotProduct_mulVec_nonneg (u - t • y)
  rw [star_trivial, mulVec_sub, mulVec_smul, sub_dotProduct, dotProduct_sub,
    smul_dotProduct, dotProduct_sub, dotProduct_smul, dotProduct_smul, cross] at e
  simp only [smul_eq_mul] at e
  linarith

theorem two_rows (f : I → ℝ) (nn : ∀ i, 0 ≤ f i) {a b : I} (ab : a ≠ b) :
    f a + f b ≤ ∑ i, f i := by
  classical
  simpa [ab] using (sum_le_sum_of_subset_of_nonneg (f := f)
    (subset_univ ({a,b} : Finset I)) (fun i _ _ => nn i))

theorem contrast (A : L → Matrix I J ℝ) (H : L → Matrix J J ℝ)
    (x y : L → J → ℝ) (h : ∀ l, (H l).PosSemidef)
    (hx : ∀ l, H l *ᵥ y l = x l) {a b : I} (ab : a ≠ b) (t : ℝ) :
    2*t*(∑ l, ((A l *ᵥ x l) a - (A l *ᵥ x l) b)) ≤
      (∑ l, energy (H l) (A l)) + 2*t^2*(∑ l, y l ⬝ᵥ x l) := by
  rw [Finset.mul_sum, Finset.mul_sum, ← sum_add_distrib]
  apply sum_le_sum
  intro l _
  have n (i : I) : 0 ≤ A l i ⬝ᵥ (H l *ᵥ A l i) := by
    simpa using (h l).dotProduct_mulVec_nonneg (A l i)
  have s := two_rows _ n ab
  have left := square (H l) (h l) (A l a) (y l) t
  have right := square (H l) (h l) (A l b) (y l) (-t)
  rw [hx l] at left right
  rw [row_sum]
  change 2*t*((A l a ⬝ᵥ x l) - (A l b ⬝ᵥ x l)) ≤ _
  linarith

theorem strict_test (g d h E : ℝ) (hh : 0 ≤ h) (hg : 0 < g) (clear : 2*h*E < g^2)
    (ineq : ∀ t : ℝ, 2*t*d ≤ E + 2*t^2*h) : d < g := by
  by_contra! hd
  rcases hh.eq_or_lt with hz | pos
  · have w := ineq ((E+1)/(2*d))
    have nz : 0 < d := hg.trans_le hd
    rw [← hz, mul_zero, add_zero] at w
    have eq : 2*((E+1)/(2*d))*d = E+1 := by field_simp
    linarith
  · have w := ineq (d/(2*h))
    field_simp at w
    nlinarith

/-- Strict pairwise guarantee. x is the actual query. No distributional premise. -/
theorem decision (A : L → Matrix I J ℝ) (H : L → Matrix J J ℝ)
    (x y : L → J → ℝ) (h : ∀ l, (H l).PosSemidef)
    (hx : ∀ l, H l *ᵥ y l = x l) (z : I → ℝ) (E : ℝ)
    (bound : (∑ l, energy (H l) (A l)) ≤ E)
    {a b : I} (ab : a ≠ b) (hg : z b < z a)
    (clear : 2*(∑ l, y l ⬝ᵥ x l)*E < (z a-z b)^2) :
    z b + (∑ l, (A l *ᵥ x l) b) < z a + (∑ l, (A l *ᵥ x l) a) := by
  have hh : 0 ≤ ∑ l, y l ⬝ᵥ x l := by
    apply sum_nonneg
    intro l _
    rw [← hx l]
    simpa using (h l).dotProduct_mulVec_nonneg (y l)
  have w := strict_test _ _ _ _ hh (sub_pos.mpr hg) clear
    (fun t => (contrast A H x y h hx (Ne.symm ab) t).trans (add_le_add bound le_rfl))
  rw [sum_sub_distrib] at w
  linarith

/-- The score norm costs at most twice the sum of branch energies. -/
theorem branches (u v : I → ℝ) :
    2 * (∑ i, (u i + v i)^2) ≤ 4 * (∑ i, ((u i)^2 + (v i)^2)) := by
  rw [Finset.mul_sum, Finset.mul_sum]
  exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (u i - v i)]

theorem gap_cost (d : I → ℝ) {a b : I} (ab : a ≠ b) :
    (d b - d a)^2 ≤ 2 * ∑ i, (d i)^2 := by
  have w := two_rows (fun i => (d i)^2) (fun _ => sq_nonneg _) ab
  nlinarith [sq_nonneg (d b + d a)]

theorem keeps (z d : I → ℝ) {a b : I} (ab : a ≠ b) (hg : z b < z a)
    (h : 2 * (∑ i, (d i)^2) < (z a-z b)^2) : z b + d b < z a + d a := by
  have w := gap_cost d ab
  by_contra! h'
  nlinarith [mul_nonneg (show 0 ≤ d b - d a - (z a - z b) by linarith)
    (show 0 ≤ d b - d a + (z a - z b) by linarith)]

omit [Fintype I] in
theorem spread (z d : I → ℝ) {a b : I} {hi lo : ℝ} (hu : d b ≤ hi)
    (hl : lo ≤ d a) (h : hi - lo < z a - z b) : z b + d b < z a + d a := by
  linarith

theorem failed (z u v : I → ℝ) {a b : I} (ab : a ≠ b) (g : ℝ)
    (nn : 0 ≤ g) (hg : g ≤ z a-z b)
    (h : z a + (u a+v a) ≤ z b + (u b+v b)) :
    g^2 ≤ 4 * ∑ i, ((u i)^2 + (v i)^2) := by
  have e := (gap_cost (fun i => u i+v i) ab).trans (branches u v)
  exact le_trans (pow_le_pow_left₀ nn (by linarith) 2) e

/-- Each subset of failed examples consumes part of the batch energy. -/
theorem batch (S : Finset L) (u v : L → I → ℝ) (g : L → ℝ) (E : ℝ)
    (bound : (∑ j, ∑ i, ((u j i)^2 + (v j i)^2)) ≤ E)
    (bad : ∀ j ∈ S, g j ^ 2 ≤ 4 * ∑ i, ((u j i)^2 + (v j i)^2)) :
    (∑ j ∈ S, g j ^ 2) ≤ 4 * E := by
  refine (sum_le_sum bad).trans ?_
  rw [← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left
    ((sum_le_sum_of_subset_of_nonneg (subset_univ S)
      (fun j _ _ => sum_nonneg fun i _ => add_nonneg (sq_nonneg _) (sq_nonneg _))).trans bound)
    (by norm_num)


/-- Turn any allocation-specific contrast test into a comparison at the base logits. -/
theorem compare_models (M C : L → Matrix I J ℝ) (H : L → Matrix J J ℝ)
    (x y : L → J → ℝ) (h : ∀ l, (H l).PosSemidef)
    (hx : ∀ l, H l *ᵥ y l = x l) (base : I → ℝ) (E : ℝ)
    (bound : (∑ l, energy (H l) (M l - C l)) ≤ E)
    {a b : I} (ab : a ≠ b)
    (test : let z := fun i => base i + ∑ l, (C l *ᵥ x l) i
            z b < z a ∧ 2*(∑ l, y l ⬝ᵥ x l)*E < (z a-z b)^2) :
    base b + (∑ l, (M l *ᵥ x l) b) < base a + (∑ l, (M l *ᵥ x l) a) := by
  have e := decision (fun l => M l - C l) H x y h hx
    (fun i => base i + ∑ l, (C l *ᵥ x l) i) E bound ab test.1 test.2
  simp only [sub_mulVec, Pi.sub_apply, sum_sub_distrib] at e
  linarith

omit [Fintype I] in
/-- Cover the integer ranks. Each allocation and rival may use a different proof. -/
theorem unanimous (plans : Set (L → ℕ)) (budget : ℕ)
    (feasible : (L → Matrix I J ℝ) → Prop) (z : (L → Matrix I J ℝ) → I → ℝ)
    (a : I) (cover : ∀ M : L → Matrix I J ℝ, (∑ l, (M l).rank) ≤ budget →
      ∃ r ∈ plans, ∀ l, (M l).rank ≤ r l)
    (each : ∀ r ∈ plans, ∀ b, a ≠ b → ∀ M, feasible M → (∀ l, (M l).rank ≤ r l) →
      z M b < z M a)
    (M : L → Matrix I J ℝ) (hf : feasible M) (hr : (∑ l, (M l).rank) ≤ budget) :
    ∀ b, a ≠ b → z M b < z M a := by
  obtain ⟨r,mem,le⟩ := cover M hr
  exact fun b ab => each r mem b ab M hf le

omit [Fintype L] in
/-- Sorting can be checked just by a threshold separating the prefix from the rest. -/
theorem cheapest [DecidableEq L] (P S : Finset L) (g : L → ℝ)
    (z : ℝ) (hz : 0 ≤ z) (lo : ∀ i ∈ P, (g i)^2 ≤ z)
    (hi : ∀ i ∈ S, i ∉ P → z ≤ (g i)^2)
    (hcard : P.card ≤ S.card) :
    (∑ i ∈ P, (g i)^2) ≤ ∑ i ∈ S, (g i)^2 := by
  have c : (P \ S).card ≤ (S \ P).card := by
    have m := card_sdiff_add_card_inter P S
    have n := card_sdiff_add_card_inter S P
    rw [inter_comm S P] at n
    omega
  have h : (∑ i ∈ P \ S, (g i)^2) ≤ ∑ i ∈ S \ P, (g i)^2 := by
    calc
      _ ≤ ∑ _i ∈ P \ S, z := sum_le_sum fun i h => lo i (mem_sdiff.mp h).1
      _ ≤ ∑ _i ∈ S \ P, z := by
        simp only [sum_const, nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr c) hz
      _ ≤ _ := sum_le_sum fun i h => hi i (mem_sdiff.mp h).1 (mem_sdiff.mp h).2
  have m := sum_inter_add_sum_sdiff P S (fun i => (g i)^2)
  have n := sum_inter_add_sum_sdiff S P (fun i => (g i)^2)
  rw [inter_comm S P] at n
  linarith

/-- Error can vanish on calibration and still reverse a binary decision.
The nonzero row of the update is (0,-2), applied to two different inputs. -/
theorem blind_direction (f : ℝ → ℝ → ℝ) (h : ∀ x y, f x y = 0*x + (-2)*y) :
    (f 1 0)^2 = 0 ∧ 0 < (1:ℝ) ∧ 1 + f 0 1 < 0 := by
  rw [h, h]
  norm_num

/-- Equality at the two-branch threshold can erase the entire gap. -/
theorem tie (m : ℝ) :
    let d := m/4
    m^2 = 4 * (d^2 + (-d)^2 + d^2 + (-d)^2) ∧ m + (-d + -d) = d + d := by
  dsimp
  constructor <;> ring

/-- Every cheaper integer allocation extends to an exact-budget allocation. -/
theorem pad (cap : L → ℕ) (b : ℕ) (room : b ≤ ∑ l, cap l)
    (x : L → ℕ) (small : (∑ l, x l) ≤ b) (h : ∀ l, x l ≤ cap l) :
    ∃ r : L → ℕ, (∑ l, r l) = b ∧ (∀ l, r l ≤ cap l) ∧ ∀ l, x l ≤ r l := by
  classical
  obtain ⟨n, hn⟩ := Nat.exists_eq_add_of_le small
  clear small
  induction n generalizing x with
  | zero => exact ⟨x, by simpa using hn.symm, h, fun _ => le_rfl⟩
  | succ n ih =>
    have lt : ∃ l, x l < cap l := by
      by_contra! contra
      have := sum_le_sum (s := univ) fun i _ => contra i
      omega
    obtain ⟨i, hi⟩ := lt
    let y := fun l => x l + if i = l then 1 else 0
    have hy : ∀ l, y l ≤ cap l := by
      intro l
      by_cases e : i = l
      · subst l
        simpa [y] using hi
      · simpa [y,e] using h l
    have tot : (∑ l, y l) = (∑ l, x l) + 1 := by
      simp [y, sum_add_distrib]
    obtain ⟨r, e, c, d⟩ := ih y hy (by omega)
    exact ⟨r, e, c, fun l => (Nat.le_add_right _ _).trans (d l)⟩

omit [Fintype I] in
/-- It suffices to test every full allocation against every rival. -/
theorem full_budget (cap : L → ℕ) (budget : ℕ) (room : budget ≤ ∑ l, cap l)
    (feasible : (L → Matrix I J ℝ) → Prop) (z : (L → Matrix I J ℝ) → I → ℝ)
    (a : I) (dim : ∀ M : L → Matrix I J ℝ, ∀ l, (M l).rank ≤ cap l)
    (each : ∀ r : L → ℕ, (∑ l, r l) = budget → (∀ l, r l ≤ cap l) →
      ∀ b, a ≠ b → ∀ M, feasible M → (∀ l, (M l).rank ≤ r l) → z M b < z M a)
    (M : L → Matrix I J ℝ) (hf : feasible M) (hr : (∑ l, (M l).rank) ≤ budget) :
    ∀ b, a ≠ b → z M b < z M a := by
  refine unanimous {r | (∑ l, r l) = budget ∧ ∀ l, r l ≤ cap l} budget
    feasible z a ?_ (fun r e => each r e.1 e.2) M hf hr
  intro A small
  obtain ⟨r, e, c, d⟩ := pad cap budget room _ small (dim A)
  exact ⟨r, ⟨e, c⟩, d⟩

#print axioms congr_nonneg
#print axioms projector
#print axioms rank_bound
#print axioms expand
#print axioms weighted
#print axioms layer
#print axioms enclosure
#print axioms nonnegative
#print axioms row_sum
#print axioms square
#print axioms two_rows
#print axioms contrast
#print axioms strict_test
#print axioms decision
#print axioms branches
#print axioms gap_cost
#print axioms keeps
#print axioms spread
#print axioms failed
#print axioms batch
#print axioms compare_models
#print axioms unanimous
#print axioms cheapest
#print axioms blind_direction
#print axioms tie
#print axioms pad
#print axioms full_budget

end Decision
