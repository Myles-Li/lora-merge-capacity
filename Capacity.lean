import Mathlib.Analysis.Convex.KreinMilman
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

open Finset
noncomputable section
namespace Capacity
variable {ι : Type} [Fintype ι]

/-- A directional quadratic loss never exceeds its linear interpolation. -/
theorem interpolate (a y q : ℝ) (hq : 0 ≤ q) (h1 : q ≤ 1) :
    (q*y - a)^2 ≤ (1-q)*a^2 + q*(y-a)^2 := by
  nlinarith [mul_nonneg (mul_nonneg hq (sub_nonneg.mpr h1)) (sq_nonneg y)]

/-- Count only nonzero slots. f is the number of fractional slots. -/
theorem slots (w : ι → ℝ) (B k : ℕ) (hk : 0 < k)
    (h : ∀ i, 0 ≤ w i)
    (cost : ∑ i, w i ≤ (B : ℝ))
    (frac : (univ.filter fun i => w i ≠ 0 ∧ w i ≠ 1).card ≤ k) :
    (univ.filter fun i => w i ≠ 0).card ≤ B+k-1 := by
  classical
  let s := univ.filter fun i => w i = 1
  let f := univ.filter fun i => w i ≠ 0 ∧ w i ≠ 1
  have dis : Disjoint s f := by
    simp [Finset.disjoint_left, s, f]
    exact fun {_} ha _ => ha
  have part : (univ.filter fun i => w i ≠ 0) = s ∪ f := by
    ext i
    simp [s,f]
    by_cases hi : w i = 1
    · simp [hi]
    · simp [hi]
  have key : (s.card : ℝ) + ∑ i ∈ f, w i ≤ B := by
    have e : ∑ i ∈ s, w i = (s.card : ℝ) := by
      calc
        _ = ∑ _i ∈ s, (1 : ℝ) := sum_congr rfl (fun i hi => (mem_filter.mp hi).2)
        _ = _ := by simp
    rw [← e, ← sum_union dis]
    exact le_trans (sum_le_sum_of_subset_of_nonneg (subset_univ _) (by
      intro i _ _; exact h i)) cost
  rw [part,card_union_of_disjoint dis]
  change f.card ≤ k at frac
  by_cases he : f.Nonempty
  · have hp : 0 < ∑ i ∈ f, w i := sum_pos (by
      intro i hi
      exact lt_of_le_of_ne (h i) (Ne.symm (mem_filter.mp hi).2.1)) he
    have hs : (s.card : ℝ) < B := by linarith
    have hs' : s.card < B := by exact_mod_cast hs
    omega
  · have he' := not_nonempty_iff_eq_empty.mp he
    simp [he'] at key ⊢
    have hs' : s.card ≤ B := by exact_mod_cast key
    omega

variable {k : ℕ}

/-- Squared distance to teacher i in the k scalar-layer family. -/
def loss (x : Fin k → ℝ) (i : Fin k) := 1 - 2*x i + ∑ j, (x j)^2

theorem distance (x : Fin k → ℝ) (i : Fin k) :
    loss x i = ∑ j, (x j - (if i = j then 1 else 0))^2 := by
  have e (j : Fin k) : (x j - (if i = j then 1 else 0))^2 =
      (x j)^2 + (if i = j then 1 - 2*x j else 0) := by
    split <;> ring
  simp_rw [e]
  rw [sum_add_distrib]
  simp [loss, add_comm]

theorem heavy (hk : 0 < k) (p : Fin k → ℝ) (hs : ∑ i, p i = 1) :
    ∃ j, 1/(k : ℝ) ≤ p j := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  by_contra! h
  have hlt : ∑ i, p i < ∑ _i : Fin k, 1/(k : ℝ) :=
    sum_lt_sum_of_nonempty (by exact ⟨⟨0,hk⟩, mem_univ _⟩) (by intro i _; exact h i)
  rw [hs] at hlt
  simp [hk'.ne'] at hlt

theorem rankOneTest (hk : 0 < k) (p : Fin k → ℝ) (hs : ∑ i, p i = 1) :
    ∃ j : Fin k, ∃ x : Fin k → ℝ, (∀ i, i ≠ j → x i = 0) ∧
      (∑ i, p i * loss x i) ≤ 1 - (1/(k : ℝ))^2 := by
  classical
  obtain ⟨j,hj⟩ := heavy hk p hs
  let t := 1/(k : ℝ)
  let x : Fin k → ℝ := fun i => if i = j then t else 0
  refine ⟨j,x,by intro i hi; simp [x,hi],?_⟩
  have norm : ∑ i, (x i)^2 = t^2 := by simp [x,ite_pow]
  have lin : ∑ i, p i * x i = p j * t := by simp [x,mul_ite]
  calc
    _ = ∑ i, (p i - 2*(p i*x i) + p i*t^2) := by
      apply sum_congr rfl
      intro i _
      simp only [loss,norm]
      ring
    _ = 1 - 2*(p j*t) + 1*t^2 := by
      rw [sum_add_distrib,sum_sub_distrib,← mul_sum,← sum_mul,hs,lin]
    _ ≤ _ := by
      change t ≤ p j at hj
      change _ ≤ 1 - t^2
      have ht : 0 ≤ t := by unfold t; positivity
      nlinarith [mul_le_mul_of_nonneg_right hj ht]

theorem mustUseAll (hk : 0 < k) (x : Fin k → ℝ)
    (h : ∀ i, loss x i ≤ 1 - (1/(k : ℝ))^2) :
    ∀ i, x i ≠ 0 := by
  intro i hi
  have a := h i
  simp only [loss,hi] at a
  have ht : 0 < (1/(k : ℝ))^2 := by positivity
  have hn : 0 ≤ ∑ j, (x j)^2 := by positivity
  linarith

theorem allWork (hk : 0 < k) (i : Fin k) :
    loss (fun _ => 1/(k : ℝ)) i ≤ 1 - (1/(k : ℝ))^2 := by
  have hk' : (1 : ℝ) ≤ k := by exact_mod_cast hk
  simp only [loss,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]
  have hk0 : (k : ℝ) ≠ 0 := by positivity
  field_simp
  nlinarith


theorem zeroFails (hk : 0 < k) (p : Fin k → ℝ) (hs : ∑ i, p i = 1) :
    1 - (1/(k : ℝ))^2 < ∑ i, p i * loss (fun _ => 0) i := by
  have ht : 0 < (1/(k : ℝ))^2 := by positivity
  simp only [loss, mul_zero, sub_zero, zero_pow (by decide : 2 ≠ 0),
    sum_const_zero, add_zero, mul_one, hs]
  linarith

/-- If the fractional columns are independent, at most k slots can be
    fractional. No global upper bound on the number of layers is used. -/
theorem slots_of_independent (w : ι → ℝ) (B k : ℕ) (hk : 0 < k)
    (h : ∀ i, 0 ≤ w i) (cost : ∑ i, w i ≤ (B : ℝ))
    (A : ι → Fin k → ℝ)
    (ind : LinearIndependent ℝ (fun j : ↥(univ.filter fun i => w i ≠ 0 ∧ w i ≠ 1) => A j.val)) :
    (univ.filter fun i => w i ≠ 0).card ≤ B+k-1 := by
  apply slots w B k hk h cost
  have u := ind.fintype_card_le_finrank
  rw [Fintype.card_coe] at u
  simpa using u

/-- Directional and support estimates combined for arbitrary numbers of
    quadratic constraints, directions and samples, in diagonal coordinates. -/
theorem rounded {σ : Type} [Fintype σ] (w : ι → ℝ) (B k : ℕ) (hk : 0 < k)
    (h : ∀ i, 0 ≤ w i) (h1 : ∀ i, w i ≤ 1)
    (cost : ∑ i, w i ≤ (B : ℝ))
    (frac : (univ.filter fun i => w i ≠ 0 ∧ w i ≠ 1).card ≤ k)
    (a y : Fin k → ι → σ → ℝ) (t : Fin k → ℝ)
    (feas : ∀ r, (∑ i, ∑ j, ((1-w i)*(a r i j)^2 +
                  w i * (y r i j - a r i j)^2)) ≤ t r) :
    (univ.filter fun i => w i ≠ 0).card ≤ B+k-1 ∧
     ∀ r, (∑ i, ∑ j, (w i*y r i j - a r i j)^2) ≤ t r := by
  refine ⟨slots w B k hk h cost frac, ?_⟩
  intro r
  exact le_trans (sum_le_sum (fun i _ => sum_le_sum
    (fun j _ => interpolate (a r i j) (y r i j) (w i) (h i) (h1 i)))) (feas r)


/- Add m scalar layers on which every teacher wants the value one.
    Thresholds here are in raw squared-error units. -/
variable {m : ℕ}
def joined (u : Fin m → ℝ) (x : Fin k → ℝ) (i : Fin k) :=
  (∑ j, (u j - 1)^2) + loss x i

theorem joinedTest (m : ℕ) (hk : 0 < k) (p : Fin k → ℝ) (hs : ∑ i, p i = 1) :
    ∃ j : Fin k, ∃ x : Fin k → ℝ, (∀ i, i ≠ j → x i = 0) ∧
    (∑ i, p i * joined (fun _ : Fin m => 1) x i) ≤ 1 - (1/(k : ℝ))^2 := by
  simpa [joined] using rankOneTest hk p hs

theorem joinedNeeds (hk : 0 < k) (u : Fin m → ℝ) (x : Fin k → ℝ) (i : Fin k)
    (h : joined u x i ≤ 1 - (1/(k : ℝ))^2) :
    (∀ j, u j ≠ 0) ∧ x i ≠ 0 := by
  have ht : 0 < (1/(k : ℝ))^2 := by positivity
  unfold joined at h
  constructor
  · intro j hj
    have lower := single_le_sum (f := fun t => (u t - 1)^2)
      (fun t _ => sq_nonneg _) (mem_univ j)
    rw [hj] at lower
    have hn : 0 ≤ loss x i := by rw [distance]; positivity
    linarith
  · intro hi
    have hn : 0 ≤ ∑ j, (u j - 1)^2 := by positivity
    have hn' : 0 ≤ ∑ j, (x j)^2 := by positivity
    simp only [loss,hi] at h
    linarith

theorem joinedWorks (m : ℕ) (hk : 0 < k) (i : Fin k) :
    joined (fun _ : Fin m => 1) (fun _ => 1/(k : ℝ)) i ≤ 1 - (1/(k : ℝ))^2 := by
  simpa [joined] using allWork hk i

#print axioms joinedTest
#print axioms joinedNeeds
#print axioms joinedWorks

#print axioms zeroFails
#print axioms slots_of_independent
#print axioms rounded

#print axioms interpolate
#print axioms slots
#print axioms distance
#print axioms heavy
#print axioms rankOneTest
#print axioms mustUseAll
#print axioms allWork
open Filter Topology

def loadVec (A : ι → Fin k → ℝ) (z : ι → ℝ) := ∑ i, z i • A i

/-- Compress along the fiber of all task slopes. Trace is minimized, not fixed. -/
theorem compress (A : ι → Fin k → ℝ) (q : ι → ℝ)
    (hq : q ∈ Set.Icc (0 : ι → ℝ) 1) :
    ∃ w ∈ Set.Icc (0 : ι → ℝ) 1, loadVec A w = loadVec A q ∧
      (∑ i, w i) ≤ ∑ i, q i ∧
      LinearIndependent ℝ (fun j : ↥(univ.filter fun i => w i ≠ 0 ∧ w i ≠ 1) => A j.val) := by
  classical
  let C := Set.Icc (0 : ι → ℝ) 1 ∩ {z | loadVec A z = loadVec A q}
  have cc : IsCompact C := isCompact_Icc.inter_right
    (isClosed_eq (by unfold loadVec; fun_prop) continuous_const)
  have qc : q ∈ C := ⟨hq,rfl⟩
  let cost := fun z : ι → ℝ => ∑ i, z i
  have cont : Continuous cost := by unfold cost; fun_prop
  obtain ⟨x,hx,ho⟩ := cc.exists_isMinOn ⟨q,qc⟩ cont.continuousOn
  let E := C ∩ {z | cost z = cost x}
  have ce : IsCompact E := cc.inter_right (isClosed_eq cont continuous_const)
  obtain ⟨w,hw⟩ := ce.extremePoints_nonempty ⟨x,hx,rfl⟩
  obtain ⟨⟨⟨box,eq⟩,val⟩,extreme⟩ := mem_extremePoints_iff_left.mp hw
  change cost w = cost x at val
  change loadVec A w = loadVec A q at eq
  refine ⟨w,box,eq,val.le.trans (ho qc),?_⟩
  let J := univ.filter fun i => w i ≠ 0 ∧ w i ≠ 1
  rw [Fintype.linearIndependent_iff]
  intro g hg j
  let v : ι → ℝ := fun i => if hi : i ∈ J then g ⟨i,hi⟩ else 0
  have hv (i : ↥J) : v i.val = g i := by simp [v,i.property]
  have zero : loadVec A v = 0 := by
    unfold loadVec
    rw [← sum_subset (subset_univ J) (by
      intro i _ hi
      simp [v,hi]), sum_subtype J (p := fun i => i ∈ J) (fun _ => Iff.rfl)]
    simpa only [hv] using hg
  let shift (t : ℝ) (i : ι) := w i + t * v i
  have small : ∀ᶠ t in 𝓝 (0 : ℝ), ∀ i, shift t i ∈ Set.Icc (0:ℝ) 1 := by
    rw [eventually_all]
    intro i
    have l : 0 ≤ w i := box.1 i
    have u : w i ≤ 1 := box.2 i
    by_cases hi : i ∈ J
    · obtain ⟨hn,hn'⟩ := (mem_filter.mp hi).2
      have c : Continuous (fun t => shift t i) := by unfold shift; fun_prop
      have h0 : shift 0 i ∈ Set.Ioo (0:ℝ) 1 := by
        simpa [shift] using And.intro (lt_of_le_of_ne l (Ne.symm hn)) (lt_of_le_of_ne u hn')
      exact ((c.continuousAt (x := 0)).eventually (isOpen_Ioo.eventually_mem h0)).mono
        (fun _ h => Set.Ioo_subset_Icc_self h)
    · exact Eventually.of_forall fun t => by simpa [shift,v,hi] using And.intro l u
  have both := small.and ((continuous_neg.continuousAt (x := (0:ℝ))).eventually
    (show ∀ᶠ t in 𝓝 (-(0:ℝ)), ∀ i, shift t i ∈ Set.Icc (0:ℝ) 1 by simpa using small))
  obtain ⟨t,⟨hp,hm⟩,ht⟩ := ((both.filter_mono (nhdsWithin_le_nhds
    (s := Set.Ioi (0:ℝ)))).and (show ∀ᶠ t in 𝓝[>] (0:ℝ), 0 < t from self_mem_nhdsWithin)).exists
  have mem (s : ℝ) (hs : ∀ i, shift s i ∈ Set.Icc (0:ℝ) 1) : shift s ∈ C := by
    refine ⟨⟨fun i => (hs i).1,fun i => (hs i).2⟩,?_⟩
    change loadVec A (shift s) = loadVec A q
    rw [← eq]
    unfold loadVec shift
    simp_rw [add_smul, mul_smul]
    rw [sum_add_distrib, ← smul_sum, show ∑ i, v i • A i = 0 from zero, smul_zero,add_zero]
  have cp := mem t hp
  have cm := mem (-t) hm
  have avg : cost (shift t) + cost (shift (-t)) = 2 * cost w := by
    simp only [cost,shift,sum_add_distrib,← mul_sum]
    ring
  have lp : cost x ≤ cost (shift t) := ho cp
  have lm : cost x ≤ cost (shift (-t)) := ho cm
  have same : shift t = w := by
    apply extreme (shift t) (show shift t ∈ E from ⟨cp,show cost (shift t) = cost x by linarith⟩)
      (shift (-t)) (show shift (-t) ∈ E from ⟨cm,show cost (shift (-t)) = cost x by linarith⟩)
    refine ⟨1/2,1/2,by norm_num,by norm_num,by norm_num,?_⟩
    ext i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul,shift]
    ring
  have hz := congrFun same j.val
  change w j.val + t * v j.val = w j.val at hz
  rw [hv] at hz
  exact (mul_eq_zero.mp (show t * g j = 0 by linarith)).resolve_left ht.ne'

#print axioms compress

theorem bridge {σ : Type} [Fintype σ] (q : ι → ℝ) (B : ℕ) (hk : 0 < k)
    (box : q ∈ Set.Icc (0 : ι → ℝ) 1) (cost : ∑ i, q i ≤ (B : ℝ))
    (a y : Fin k → ι → σ → ℝ) (t : Fin k → ℝ)
    (feas : ∀ r, (∑ i, ∑ j, ((1-q i)*(a r i j)^2 +
                  q i * (y r i j - a r i j)^2)) ≤ t r) :
    ∃ w : ι → ℝ, (univ.filter fun i => w i ≠ 0).card ≤ B+k-1 ∧
     ∀ r, (∑ i, ∑ j, (w i*y r i j - a r i j)^2) ≤ t r := by
  let A := fun i r => ∑ j, ((y r i j - a r i j)^2 - (a r i j)^2)
  obtain ⟨w,hw,he,hc,hi⟩ := compress A q box
  have count := hi.fintype_card_le_finrank
  rw [Fintype.card_coe,Module.finrank_pi,Fintype.card_fin] at count
  refine ⟨w,rounded w B k hk hw.1 hw.2 (hc.trans cost) count a y t ?_⟩
  intro r
  have aff (z : ι → ℝ) :
      (∑ i, ∑ j, ((1-z i)*(a r i j)^2 + z i * (y r i j - a r i j)^2)) =
        (∑ i, ∑ j, (a r i j)^2) + loadVec A z r := by
    simp only [loadVec,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,A,mul_sum,← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    ring
  rw [aff w,he,← aff q]
  exact feas r

/-- General rectangular layers written in the orthonormal output coordinates
of the relaxation. Padding with zero rows/columns permits unequal shapes. -/
theorem matrixBound {L N S : Type} [Fintype L] [Fintype N] [Fintype S]
    [DecidableEq ι] (q : L × ι → ℝ) (B : ℕ) (hk : 0 < k)
    (box : q ∈ Set.Icc (0 : L × ι → ℝ) 1) (cost : ∑ i, q i ≤ (B : ℝ))
    (D : Fin k → L → Matrix ι N ℝ) (V : L → Matrix ι N ℝ)
    (X : Fin k → L → Matrix N S ℝ) (t : Fin k → ℝ)
    (feas : ∀ r, (∑ l, ∑ i, ∑ j,
       ((1-q (l,i))*((D r l * X r l) i j)^2 + q (l,i) *
        ((V l * X r l) i j - (D r l * X r l) i j)^2)) ≤ t r) :
    ∃ M : L → Matrix ι N ℝ, (∑ l, (M l).rank) ≤ B+k-1 ∧
      ∀ r, (∑ l, ∑ i, ∑ j, (((M l - D r l) * X r l) i j)^2) ≤ t r := by
  classical
  let a := fun r (p : L × ι) j => (D r p.1 * X r p.1) p.2 j
  let y := fun r (p : L × ι) j => (V p.1 * X r p.1) p.2 j
  obtain ⟨w,hw,he⟩ := bridge q B hk box cost a y t (by
    intro r
    rw [Fintype.sum_prod_type]
    exact feas r)
  let M := fun l => Matrix.diagonal (fun i => w (l,i)) * V l
  refine ⟨M,?_,?_⟩
  · apply le_trans _ hw
    rw [card_filter,Fintype.sum_prod_type]
    apply sum_le_sum
    intro l _
    unfold M
    apply le_trans (Matrix.rank_mul_le_left _ _)
    rw [Matrix.rank_diagonal,Fintype.card_subtype,card_filter]
  · intro r
    have h := he r
    rw [Fintype.sum_prod_type] at h
    simpa only [M,Matrix.sub_mul,Matrix.mul_assoc,Matrix.sub_apply,
      Matrix.diagonal_mul,a,y] using h

#print axioms bridge
#print axioms matrixBound

def used {n : ℕ} (x : Fin n → ℝ) := (univ.filter fun j => x j ≠ 0).card

def cut (k : ℕ) : ℝ := 1 - (1/(k : ℝ))^2

def weightedOK (m k b : ℕ) := ∀ p : Fin k → ℝ, (∀ i, 0 ≤ p i) → (∑ i, p i) = 1 →
    ∃ u : Fin m → ℝ, ∃ x : Fin k → ℝ,
      used u + used x ≤ b ∧ (∑ i, p i * joined u x i) ≤ cut k

def sharedOK (m k b : ℕ) := ∃ u : Fin m → ℝ, ∃ x : Fin k → ℝ,
    used u + used x ≤ b ∧ ∀ i, joined u x i ≤ cut k

theorem fullUse {n : ℕ} (x : Fin n → ℝ) (h : ∀ i, x i ≠ 0) : used x = n := by
  simp [used,h]

theorem sharp (m : ℕ) (hk : 0 < k) (b : ℕ) :
    (weightedOK m k b ↔ m + 1 ≤ b) ∧ (sharedOK m k b ↔ m + k ≤ b) := by
  classical
  let i : Fin k := ⟨0,hk⟩
  constructor
  · constructor
    · intro h
      obtain ⟨u,x,c,f⟩ := h (fun j => if i = j then 1 else 0)
        (by intro j; split <;> norm_num) (by simp)
      have e : joined u x i ≤ cut k := by simpa using f
      obtain ⟨hu,hi⟩ := joinedNeeds hk u x i e
      have hx : 0 < used x := card_pos.mpr ⟨i,mem_filter.mpr ⟨mem_univ _,hi⟩⟩
      rw [fullUse _ hu] at c
      omega
    · intro h p _ hp
      obtain ⟨j,x,hx,f⟩ := joinedTest m hk p hp
      refine ⟨_,_,?_,f⟩
      have sub : (univ.filter fun a => x a ≠ 0) ⊆ ({j} : Finset (Fin k)) := by
        intro a ha
        exact mem_singleton.mpr (Classical.byContradiction fun ne => (mem_filter.mp ha).2 (hx a ne))
      have cx : used x ≤ 1 := by simpa [used] using card_le_card sub
      rw [fullUse _ (fun _ => one_ne_zero)]
      omega
  · constructor
    · rintro ⟨u,x,c,h⟩
      rw [fullUse u (joinedNeeds hk u x i (h i)).1,
          fullUse x (fun j => (joinedNeeds hk u x j (h j)).2)] at c
      exact c
    · intro h
      refine ⟨_,_,?_,joinedWorks m hk⟩
      rw [fullUse _ (fun _ => one_ne_zero),fullUse _ (fun _ => by positivity)]
      exact h

/-- Algebra of the balanced selection reduction, without a complexity model. -/
def off (v x : ι → ℝ) := ∑ i, (x i - (1 + v i))^2
def cap (v : ι → ℝ) (S : Finset ι) := (S.card : ℝ) + ∑ i, (v i)^2

theorem balanced (v x : ι → ℝ) (S : Finset ι)
    (h : ∀ i ∈ S, x i = 0) :
    (off v x ≤ cap v S ∧ off (-v) x ≤ cap v S) ↔
      (∀ i ∉ S, x i = 1) ∧ ∑ i ∈ S, v i = 0 := by
  classical
  let a := ∑ i ∈ Sᶜ, (x i - 1)^2
  let d := ∑ i, (1 - x i) * v i
  have splitLoss : ∑ i, (x i - 1)^2 = (S.card : ℝ) + a := by
    rw [← sum_add_sum_compl S]
    have e : ∑ i ∈ S, (x i - 1)^2 = (S.card : ℝ) := by
      calc
        _ = ∑ _i ∈ S, (1:ℝ) := sum_congr rfl (by intro i hi; rw [h i hi]; norm_num)
        _ = _ := by simp
    rw [e]
  have pos : off v x = cap v S + a + 2*d := by
    calc
      _ = ∑ i, (((x i - 1)^2 + (v i)^2) + 2*((1-x i)*v i)) :=
        sum_congr rfl (by intro i _; ring)
      _ = _ := by
        rw [sum_add_distrib,sum_add_distrib,← mul_sum,splitLoss]
        unfold d cap
        ring
  have neg : off (-v) x = cap v S + a - 2*d := by
    calc
      _ = ∑ i, (((x i - 1)^2 + (v i)^2) - 2*((1-x i)*v i)) :=
        sum_congr rfl (by intro i _; simp only [Pi.neg_apply]; ring)
      _ = _ := by
        rw [sum_sub_distrib,sum_add_distrib,← mul_sum,splitLoss]
        unfold d cap
        ring
  have ident (hf : ∀ i ∉ S, x i = 1) : d = ∑ i ∈ S, v i := by
    unfold d
    rw [← sum_subset (subset_univ S) (by intro i _ hi; simp [hf i hi])]
    exact sum_congr rfl (by intro i hi; simp [h i hi])
  rw [pos,neg]
  constructor
  · rintro ⟨hp,hm⟩
    have ha : 0 ≤ a := sum_nonneg (fun _ _ => sq_nonneg _)
    have hf : ∀ i ∉ S, x i = 1 := by
      intro i hi
      have le : (x i - 1)^2 ≤ a :=
        single_le_sum (f := fun j => (x j - 1)^2) (fun _ _ => sq_nonneg _) (mem_compl.mpr hi)
      nlinarith
    exact ⟨hf, by rw [← ident hf]; linarith⟩
  · rintro ⟨hf,hs⟩
    have ha : a = 0 := sum_eq_zero (by intro i hi; simp [hf i (mem_compl.mp hi)])
    rw [ident hf,hs,ha]
    simp

#print axioms fullUse
#print axioms sharp
#print axioms balanced

open Matrix in
theorem isometry {S : Type} [Fintype S] [DecidableEq ι]
    (U : Matrix ι ι ℝ) (h : Uᵀ * U = 1) (Z : Matrix ι S ℝ) :
    (∑ i, ∑ j, ((U * Z) i j)^2) = ∑ i, ∑ j, (Z i j)^2 := by
  have gram : (U * Z)ᵀ * (U * Z) = Zᵀ * Z := by
    rw [transpose_mul,Matrix.mul_assoc,← Matrix.mul_assoc Uᵀ U Z,h,Matrix.one_mul]
  rw [sum_comm, sum_comm (f := fun i j => (Z i j)^2)]
  apply sum_congr rfl
  intro j _
  have hj := congrArg (fun T : Matrix S S ℝ => T j j) gram
  simpa only [Matrix.mul_apply,Matrix.transpose_apply,pow_two] using hj

open Matrix in
/-- Return to the original output coordinates, with an orthogonal frame per layer. -/
theorem inOriginalBasis {L N S : Type} [Fintype L] [Fintype N] [Fintype S]
    [DecidableEq ι] (q : L × ι → ℝ) (B : ℕ) (hk : 0 < k)
    (box : q ∈ Set.Icc (0 : L × ι → ℝ) 1) (cost : ∑ i, q i ≤ (B : ℝ))
    (U : L → Matrix ι ι ℝ) (orth : ∀ l, (U l)ᵀ * U l = 1)
    (inv : ∀ l, U l * (U l)ᵀ = 1)
    (D : Fin k → L → Matrix ι N ℝ) (V : L → Matrix ι N ℝ)
    (X : Fin k → L → Matrix N S ℝ) (t : Fin k → ℝ)
    (feas : ∀ r, (∑ l, ∑ i, ∑ j,
       ((1-q (l,i))*(((U l)ᵀ * D r l * X r l) i j)^2 + q (l,i) *
        (((U l)ᵀ * V l * X r l) i j - ((U l)ᵀ * D r l * X r l) i j)^2)) ≤ t r) :
    ∃ M : L → Matrix ι N ℝ, (∑ l, (M l).rank) ≤ B+k-1 ∧
      ∀ r, (∑ l, ∑ i, ∑ j, (((M l - D r l) * X r l) i j)^2) ≤ t r := by
  obtain ⟨M,c,f⟩ := matrixBound q B hk box cost (fun r l => (U l)ᵀ * D r l)
    (fun l => (U l)ᵀ * V l) X t feas
  refine ⟨fun l => U l * M l,le_trans (sum_le_sum fun l _ => rank_mul_le_right _ _) c,?_⟩
  intro r
  apply le_trans _ (f r)
  apply le_of_eq
  apply sum_congr rfl
  intro l _
  have e := isometry (U l) (orth l) ((M l - (U l)ᵀ * D r l) * X r l)
  rw [← Matrix.mul_assoc, Matrix.mul_sub, ← Matrix.mul_assoc,inv,Matrix.one_mul] at e
  exact e

#print axioms isometry
#print axioms inOriginalBasis

end Capacity

