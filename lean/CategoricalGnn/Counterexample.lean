module

public import Mathlib.Data.Fintype.Basic
public import Mathlib.Data.Fintype.Prod
/-!
# The grid arithmetic with an absorbing overflow element

Formal counterpart of the grid arithmetic `grid(2)` in `src/categorical_gnn/arithmetic.py`
and of the manuscript's remark (after `prop:evaluation`) that the evaluation proposition
fails for "the grid arithmetic, where a product can leave the grid".

The carrier has four elements: `0`, `1/2`, `1` and `over` (overflow).  Both operations
are total.  `over` absorbs both operations, a sum above one is `over`, and a product
that is not one of `0, 1/2, 1` is `over` (only `1/2 * 1/2 = 1/4` can occur).

All statements are about this one four-element arithmetic with denominator two.  They are
proved by `decide` over the finite carrier, i.e. by exhaustive case analysis.  The
semiring laws are checked individually below, so that the claim "this is not a
semiring" is a list of proved facts and not an assertion.
-/

@[expose] public section

namespace CategoricalGnn

namespace Grid

/-- The carrier of `grid(2)`: the points `0, 1/2, 1` of the unit interval with
denominator two, and one overflow element. -/
inductive G
  | zero
  | half
  | one
  | over
  deriving DecidableEq

/-- The four elements, listed once each. -/
instance : Fintype G :=
  ⟨{G.zero, G.half, G.one, G.over}, fun x => by cases x <;> decide⟩

open G

/-- Addition of `grid(2)`: `over` absorbs, `0` is neutral, and a sum above one is
`over` (the `lift` of `+` in `arithmetic.py::grid`). -/
def add : G → G → G
  | over, _ => over
  | _, over => over
  | zero, y => y
  | x, zero => x
  | half, half => one
  | _, _ => over

/-- Multiplication of `grid(2)`: `over` absorbs, and a product that leaves the grid is
`over`.  The only such case is `1/2 * 1/2 = 1/4`. -/
def mul : G → G → G
  | over, _ => over
  | _, over => over
  | zero, _ => zero
  | _, zero => zero
  | one, y => y
  | x, one => x
  | half, half => over

/-- The `nonneg` predicate of `grid(2)`: every element except `over`. -/
def NonOver (x : G) : Prop := x ≠ over

instance : DecidablePred NonOver := fun x => inferInstanceAs (Decidable (x ≠ over))

/-- The `unit` predicate of `grid(2)`: equality with `1`. -/
def IsUnit' (x : G) : Prop := x = one

instance : DecidablePred IsUnit' := fun x => inferInstanceAs (Decidable (x = one))

/-- Addition of the grid arithmetic is commutative. -/
theorem add_comm' : ∀ a b : G, add a b = add b a := by decide

/-- Addition of the grid arithmetic is associative.  (A sum is `over` exactly when the
true sum exceeds one, which does not depend on bracketing.) -/
theorem add_assoc' : ∀ a b c : G, add (add a b) c = add a (add b c) := by decide

/-- Multiplication of the grid arithmetic is commutative. -/
theorem mul_comm' : ∀ a b : G, mul a b = mul b a := by decide

/-- `zero` is neutral for grid addition. -/
theorem zero_add' : ∀ a : G, add zero a = a := by decide

/-- `one` is neutral for grid multiplication. -/
theorem one_mul' : ∀ a : G, mul one a = a := by decide

/-- Associativity of grid multiplication fails: `(1/2 * 1/2) * 0` is `over`, while
`1/2 * (1/2 * 0)` is `0`. -/
theorem mul_assoc_fails : ¬ ∀ a b c : G, mul (mul a b) c = mul a (mul b c) := by decide

/-- The witness behind `mul_assoc_fails`, stated as an explicit inequality. -/
theorem mul_assoc_witness : mul (mul half half) zero ≠ mul half (mul half zero) := by
  decide

/-- Distributivity fails: `1/2 * (1/2 + 1/2)` is `1/2`, while
`1/2 * 1/2 + 1/2 * 1/2` is `over`. -/
theorem left_distrib_fails :
    ¬ ∀ a b c : G, mul a (add b c) = add (mul a b) (mul a c) := by decide

/-- The witness behind `left_distrib_fails`, stated as an explicit inequality. -/
theorem left_distrib_witness :
    mul half (add half half) ≠ add (mul half half) (mul half half) := by decide

/-- `zero` is not absorbing for multiplication: `over * 0 = over`.  So the carrier with
these operations has no multiplicative annihilator `0`, as a semiring requires. -/
theorem zero_mul_fails : ¬ ∀ a : G, mul zero a = zero := by decide

/-- A two-term sum in the grid arithmetic. -/
def sum2 (f : Bool → G) : G := add (f false) (f true)

/-- The predicted value `∑ s, A o s * D s` for `S = Bool`, with the two-term sum folded
as in `generative.py`. -/
def predict (A : Bool → Bool → G) (D : Bool → G) (o : Bool) : G :=
  sum2 fun s => mul (A o s) (D s)

/-- The likelihood of the counterexample: every entry is `1/2`. -/
def Aex : Bool → Bool → G := fun _ _ => half

/-- The prior of the counterexample: both entries are `1/2`. -/
def Dex : Bool → G := fun _ => half

/-- `Aex` satisfies the non-overflow and unit-column conditions: each entry is not
`over`, and each column sums to `one` in the grid. -/
theorem Aex_stochastic :
    (∀ o s, NonOver (Aex o s)) ∧ (∀ s, IsUnit' (sum2 fun o => Aex o s)) := by decide

/-- `Dex` satisfies the non-overflow and unit conditions. -/
theorem Dex_stochastic : (∀ s, NonOver (Dex s)) ∧ IsUnit' (sum2 Dex) := by decide

/-- Necessity side of `prop:evaluation`: for `Aex` and `Dex`, which satisfy the grid
versions of the non-negativity and unit sequents, every predicted value is `over`.
So the evaluation interpretation does not send the law sequents to consequences of the
stochastic theory over this arithmetic. -/
theorem predict_overflow : ∀ o, predict Aex Dex o = over := by decide

/-- The predicted values are not accepted by the `nonneg` predicate, and their sum is
not accepted by the `unit` predicate. -/
theorem predict_not_law :
    (∀ o, ¬ NonOver (predict Aex Dex o)) ∧ ¬ IsUnit' (sum2 (predict Aex Dex)) := by
  decide

/-- Summary of the counterexample: there are `A` and `D` on `Bool × Bool` satisfying
the grid non-overflow and unit-column conditions whose predicted values all overflow. -/
theorem exists_stochastic_with_overflowing_prediction :
    ∃ (A : Bool → Bool → G) (D : Bool → G),
      (∀ o s, NonOver (A o s)) ∧ (∀ s, IsUnit' (sum2 fun o => A o s)) ∧
      (∀ s, NonOver (D s)) ∧ IsUnit' (sum2 D) ∧
      ∀ o, predict A D o = over :=
  ⟨Aex, Dex, Aex_stochastic.1, Aex_stochastic.2, Dex_stochastic.1, Dex_stochastic.2,
    predict_overflow⟩

end Grid

end CategoricalGnn
