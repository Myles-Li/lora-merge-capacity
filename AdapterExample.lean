import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/- Two scalar layers, identical unit inputs. The teachers want (1,0) and (0,1).
   A single active scalar layer costs one unit of total rank. -/
namespace AdapterExample

def errA (x y : ℝ) := (x - 1)^2 + y^2
def errB (x y : ℝ) := x^2 + (y - 1)^2
def one (x y : ℝ) := x = 0 ∨ y = 0
def weighted (p x y : ℝ) := p * errA x y + (1-p) * errB x y

theorem one_worst (x y : ℝ) (h : one x y) :
    1 ≤ max (errA x y) (errB x y) := by
  rcases h with h | h
  · apply le_trans _ (le_max_left _ _)
    unfold errA
    rw [h]
    nlinarith [sq_nonneg y]
  · apply le_trans _ (le_max_right _ _)
    unfold errB
    rw [h]
    nlinarith [sq_nonneg x]

theorem one_attains : one 0 0 ∧ max (errA 0 0) (errB 0 0) = 1 := by
  norm_num [one,errA,errB]

theorem half_lower (x y : ℝ) (h : one x y) :
    3 / 4 ≤ weighted (1/2) x y := by
  unfold weighted errA errB
  rcases h with h | h
  · rw [h]
    nlinarith [sq_nonneg (y-1/2)]
  · rw [h]
    nlinarith [sq_nonneg (x-1/2)]

theorem any_weight_upper (p : ℝ) :
    ∃ x y, one x y ∧ weighted p x y ≤ 3 / 4 := by
  by_cases h : p ≤ 1/2
  · refine ⟨0,1/2,Or.inl rfl,?_⟩
    unfold weighted errA errB
    linarith
  · refine ⟨1/2,0,Or.inr rfl,?_⟩
    unfold weighted errA errB
    linarith

theorem two_worst (x y : ℝ) :
    1 / 2 ≤ max (errA x y) (errB x y) := by
  have a := le_max_left (errA x y) (errB x y)
  have b := le_max_right (errA x y) (errB x y)
  unfold errA errB at *
  nlinarith [sq_nonneg (x-1/2), sq_nonneg (y-1/2)]

theorem two_attains :
    max (errA (1/2) (1/2)) (errB (1/2) (1/2)) = 1/2 := by
  norm_num [errA,errB]
#print axioms one_worst
#print axioms one_attains
#print axioms half_lower
#print axioms any_weight_upper
#print axioms two_worst
#print axioms two_attains
end AdapterExample
