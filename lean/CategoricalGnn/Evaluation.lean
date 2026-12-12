module

public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.Ring.Defs
public import Mathlib.Data.Fintype.BigOperators

/-!
# Evaluation of a discrete generative model

Formal counterpart of `prop:evaluation` in `docs/manuscript/03_generative.md` and of the
evaluation step in `src/categorical_gnn/generative.py`.

Tensors are functions on finite types: a likelihood `A : O → S → R` (outcome, state),
a prior `D : S → R`, and a transition `B : S → S → R` (next, previous).  The value
type `R` is a commutative semiring, and the statements that need an order also take
`[PartialOrder R] [IsOrderedRing R]`.  Nothing here is specific to the reals.

Scope: sums and products are the semiring operations of `R`, so the statements are the
`ℚ`-like case of the manuscript.  The manuscript's remark that evaluation can fail for
floating point and for the grid arithmetic is the subject of `Counterexample.lean`.
-/

@[expose] public section

namespace CategoricalGnn

open Finset

section Defs

variable {O S T U R : Type*} [CommSemiring R]

/-- `IsLaw p` says that `p : S → R` has non-negative entries that sum to one.  It is the
Lean form of the non-negativity and unit sequents for a probability vector such as `D`
in the stochastic theory (manuscript `def:theories`, equation `eq:law`).  Here "unit"
is equality with `1`. -/
structure IsLaw [Fintype S] [PartialOrder R] (p : S → R) : Prop where
  /-- Every entry is non-negative. -/
  nonneg : ∀ s, 0 ≤ p s
  /-- The entries sum to `1`. -/
  sum_eq_one : ∑ s, p s = 1

/-- `IsKernel K` says that `K : T → S → R` is column-stochastic: each entry is
non-negative and, for every `s`, the entries `K t s` over `t` sum to one.  It is the
Lean form of the sequents for a likelihood `A[o, s]` or a transition `B[s', s]`. -/
structure IsKernel [Fintype T] [PartialOrder R] (K : T → S → R) : Prop where
  /-- Every entry is non-negative. -/
  nonneg : ∀ t s, 0 ≤ K t s
  /-- Each column sums to `1`. -/
  sum_eq_one : ∀ s, ∑ t, K t s = 1

/-- Push a vector `p : S → R` forward through a kernel `K : T → S → R`:
`push K p t = ∑ s, K t s * p s`.  With `K = A` and `p = D` this is the predicted
outcome value `∑ s, A o s * D s` of equation `eq:evaluation`; with `K = B` it is the
pushed-forward prior of a transition. -/
def push [Fintype S] (K : T → S → R) (p : S → R) (t : T) : R :=
  ∑ s, K t s * p s

/-- Prediction is the push-forward through the likelihood: the value
`∑ s, A o s * D s` of the manuscript's evaluation interpretation `ι(p)(o)`.
(`predict` in `generative.py`.) -/
abbrev predict [Fintype S] (A : O → S → R) (D : S → R) : O → R := push A D

/-- Composite of kernels: `comp K J u s = ∑ t, J u t * K t s`, where `K : T → S → R`
and `J : U → T → R`.  It is matrix multiplication `J ⬝ K`, and it is the kernel that
the manuscript calls the composite `B ; A` when `K = B` and `J = A`. -/
def comp [Fintype T] (K : T → S → R) (J : U → T → R) (u : U) (s : S) : R :=
  ∑ t, J u t * K t s

end Defs

section Unordered

variable {O S T U R : Type*} [CommSemiring R]

/-- Mass conservation without any order: if every column of `K` sums to one and `p`
sums to one, then `push K p` sums to one.  This is the unit-sequent half of
`prop:evaluation`; it uses only commutativity and distributivity (the manuscript's
proof "commutativity, associativity and distributivity"). -/
theorem sum_push_eq_one [Fintype S] [Fintype T] {K : T → S → R} {p : S → R}
    (hK : ∀ s, ∑ t, K t s = 1) (hp : ∑ s, p s = 1) :
    ∑ t, push K p t = 1 := by
  unfold push
  rw [Finset.sum_comm]
  simp_rw [← Finset.sum_mul, hK, one_mul, hp]

/-- The evaluation proposition on unit sums (manuscript `prop:evaluation`, unit
sequent): if the columns of `A` sum to one and `D` sums to one, the predicted values
`∑ s, A o s * D s` sum to one over `o`. -/
theorem sum_predict_eq_one [Fintype O] [Fintype S] {A : O → S → R} {D : S → R}
    (hA : ∀ s, ∑ o, A o s = 1) (hD : ∑ s, D s = 1) :
    ∑ o, predict A D o = 1 :=
  sum_push_eq_one hA hD

/-- Functoriality of prediction on the nose: pushing through `K` and then `J` equals
pushing through the composite kernel `comp K J`.  This is the statement that evaluation
`D ; A` of the manuscript's Markov-category reading is computed by matrix multiplication
(`generative.py`, the exact rational check against the string diagram). -/
theorem push_push [Fintype S] [Fintype T] (K : T → S → R) (J : U → T → R) (p : S → R) :
    push J (push K p) = push (comp K J) p := by
  funext u
  unfold push comp
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp_rw [mul_assoc]

/-- Prediction through a transition and then the likelihood equals prediction through
the composite kernel `comp B A`: `∑ s', A o s' * (∑ s, B s' s * D s)` equals
`∑ s, (∑ s', A o s' * B s' s) * D s`. -/
theorem predict_push [Fintype S] [Fintype T] (A : O → T → R) (B : T → S → R)
    (D : S → R) :
    predict A (push B D) = predict (comp B A) D :=
  push_push B A D

end Unordered

section Ordered

variable {O S T U R : Type*} [CommSemiring R] [PartialOrder R] [IsOrderedRing R]

/-- Non-negative kernel applied to a non-negative vector gives a non-negative result.
This is the non-negativity half of `prop:evaluation`, where the manuscript assumes that
sums and products of non-negative elements are non-negative. -/
theorem push_nonneg [Fintype S] {K : T → S → R} {p : S → R}
    (hK : ∀ t s, 0 ≤ K t s) (hp : ∀ s, 0 ≤ p s) (t : T) : 0 ≤ push K p t :=
  Finset.sum_nonneg fun s _ => mul_nonneg (hK t s) (hp s)

/-- A kernel applied to a law is a law: `push K p` is non-negative and sums to one when
`K` is column-stochastic and `p` is a law.  With `K = B` this is the pushed-forward
prior of a transition. -/
theorem IsKernel.isLaw_push [Fintype S] [Fintype T] {K : T → S → R} {p : S → R}
    (hK : IsKernel K) (hp : IsLaw p) : IsLaw (push K p) where
  nonneg := push_nonneg hK.nonneg hp.nonneg
  sum_eq_one := sum_push_eq_one hK.sum_eq_one hp.sum_eq_one

/-- The composite of two column-stochastic kernels is column-stochastic. -/
theorem IsKernel.comp [Fintype S] [Fintype T] [Fintype U] {K : T → S → R}
    {J : U → T → R} (hK : IsKernel K) (hJ : IsKernel J) :
    IsKernel (CategoricalGnn.comp K J) where
  nonneg u s := Finset.sum_nonneg fun t _ => mul_nonneg (hJ.nonneg u t) (hK.nonneg t s)
  sum_eq_one s := by
    unfold CategoricalGnn.comp
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_mul, hJ.sum_eq_one, one_mul, hK.sum_eq_one]

/-- Evaluation maps a stochastic pair to a law (manuscript `prop:evaluation`, whole
statement over an ordered commutative semiring): if `A` is column-stochastic and `D` is
a law, then the predicted outcome values form a law on `O`. -/
theorem predict_isLaw [Fintype O] [Fintype S] {A : O → S → R} {D : S → R}
    (hA : IsKernel A) (hD : IsLaw D) : IsLaw (predict A D) :=
  hA.isLaw_push hD

/-- Each predicted value is non-negative when all entries of `A` and `D` are. -/
theorem predict_nonneg [Fintype S] {A : O → S → R} {D : S → R}
    (hA : ∀ o s, 0 ≤ A o s) (hD : ∀ s, 0 ≤ D s) (o : O) : 0 ≤ predict A D o :=
  push_nonneg hA hD o

/-- Prediction through a transition `B` and then `A`, for a stochastic `A`, `B` and a
law `D`, is the law obtained from the composite kernel `comp B A`; both routes give the
same law on `O`, and that law is a law. -/
theorem predict_push_isLaw [Fintype O] [Fintype S] [Fintype T] {A : O → T → R}
    {B : T → S → R} {D : S → R} (hA : IsKernel A) (hB : IsKernel B) (hD : IsLaw D) :
    IsLaw (predict A (push B D)) ∧
      predict A (push B D) = predict (comp B A) D ∧
      IsKernel (comp B A) :=
  ⟨hA.isLaw_push (hB.isLaw_push hD), predict_push A B D, hB.comp hA⟩

end Ordered

end CategoricalGnn
