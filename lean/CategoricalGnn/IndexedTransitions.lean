module

public import CategoricalGnn.Evaluation
public import CategoricalGnn.Markov

/-!
# Indexed transition families (`B_regime`, `B_t`) and finite-horizon rollouts

Formal counterpart of issue 23 (`src/categorical_gnn/indexed.py`): a transition family
indexed by an exogenous regime or time phase `k : K` together with an action `u : U`.

* `rollout`: multi-step non-stationary push-forward of an initial law `D` through a finite
  schedule `steps : List (K × U)` of `(index, action)` pairs.
* `rollout_isLaw`: over any ordered commutative semiring, pushing a law `D` through any
  finite schedule of column-stochastic slices `B k u` preserves `IsLaw`.
* `rollout_predict_isLaw`: predicting outcomes through a column-stochastic likelihood `A`
  after any finite non-stationary rollout yields an outcome law.
* `rolloutKernel`, `rolloutKernel_isKernel`, `rollout_eq_push_rolloutKernel`: functorial
  composition of distinct per-step transition kernels over a finite horizon.
* `model_indexed_iff_curry`: currying an exogenous index `k : K` with `u : U` into the
  control sort `K × U` of the single-factor rational stochastic theory matches the indexed
  column-stochastic condition slice by slice.
-/

@[expose] public section

namespace CategoricalGnn

open Finset

section IndexedRollout

variable {O S K U R : Type*}

/-- Multi-step non-stationary push-forward of a state vector `D` through an indexed family
of transition kernels `B k u` along a finite schedule `steps : List (K × U)`. -/
def rollout [Fintype S] [CommSemiring R] (B : K → U → S → S → R) (D : S → R) :
    List (K × U) → (S → R)
  | [] => D
  | (k, u) :: steps => rollout B (push (B k u) D) steps

/-- The identity kernel `δ(s', s)` on a finite state space with decidable equality. -/
def idKernel [DecidableEq S] [CommSemiring R] (s' s : S) : R :=
  if s' = s then 1 else 0

/-- Pushing any vector through the identity kernel returns the same vector. -/
theorem push_idKernel [Fintype S] [DecidableEq S] [CommSemiring R] (p : S → R) :
    push (idKernel (S := S) (R := R)) p = p := by
  funext s'
  unfold push idKernel
  simp [Finset.sum_ite_eq]

/-- The composite transition kernel of a finite non-stationary schedule `steps : List (K × U)`. -/
def rolloutKernel [Fintype S] [DecidableEq S] [CommSemiring R] (B : K → U → S → S → R) :
    List (K × U) → (S → S → R)
  | [] => idKernel
  | (k, u) :: steps => comp (B k u) (rolloutKernel B steps)

/-- Multi-step non-stationary rollout equals pushing `D` through the composite kernel
`rolloutKernel B steps`. -/
theorem rollout_eq_push_rolloutKernel [Fintype S] [DecidableEq S] [CommSemiring R]
    (B : K → U → S → S → R) :
    ∀ (steps : List (K × U)) (D : S → R),
      rollout B D steps = push (rolloutKernel B steps) D
  | [], D => (push_idKernel D).symm
  | (k, u) :: steps, D => by
    show rollout B (push (B k u) D) steps = push (comp (B k u) (rolloutKernel B steps)) D
    rw [rollout_eq_push_rolloutKernel B steps (push (B k u) D), push_push]

section Ordered

variable [CommSemiring R] [PartialOrder R] [IsOrderedRing R]

/-- The identity kernel is column-stochastic. -/
theorem idKernel_isKernel [Fintype S] [DecidableEq S] :
    IsKernel (idKernel (S := S) (R := R)) where
  nonneg s' s := by
    unfold idKernel
    split_ifs
    · exact zero_le_one
    · exact le_rfl
  sum_eq_one s := by
    unfold idKernel
    simp

/-- The composite transition kernel of any finite schedule of column-stochastic slices is
column-stochastic. -/
theorem rolloutKernel_isKernel [Fintype S] [DecidableEq S] {B : K → U → S → S → R}
    (hB : ∀ k u, IsKernel (B k u)) :
    ∀ steps : List (K × U), IsKernel (rolloutKernel B steps)
  | [] => idKernel_isKernel
  | (k, u) :: steps => (hB k u).comp (rolloutKernel_isKernel hB steps)

/-- Multi-step non-stationary rollout preserves `IsLaw` over any ordered commutative semiring. -/
theorem rollout_isLaw [Fintype S] {B : K → U → S → S → R}
    (hB : ∀ k u, IsKernel (B k u)) :
    ∀ (steps : List (K × U)) {D : S → R}, IsLaw D → IsLaw (rollout B D steps)
  | [], _, hD => hD
  | (k, u) :: steps, _, hD => rollout_isLaw hB steps ((hB k u).isLaw_push hD)

/-- Horizon outcome prediction `rollout ; A` preserves `IsLaw` over any ordered commutative
semiring whenever `A`, every slice `B k u`, and `D` are stochastic. -/
theorem rollout_predict_isLaw [Fintype O] [Fintype S] {A : O → S → R} {B : K → U → S → S → R}
    {D : S → R} (hA : IsKernel A) (hB : ∀ k u, IsKernel (B k u)) (hD : IsLaw D)
    (steps : List (K × U)) :
    IsLaw (predict A (rollout B D steps)) :=
  predict_isLaw hA (rollout_isLaw hB steps hD)

end Ordered

end IndexedRollout

end CategoricalGnn

namespace CategoricalGnn.ManySorted.Generative

local instance : CommSemiring ratArith.R := inferInstanceAs (CommSemiring ℚ)
local instance : PartialOrder ratArith.R := inferInstanceAs (PartialOrder ℚ)

/-- Currying an exogenous index `k : K` with `u : U` into the control sort `K × U` of the
rational single-factor stochastic theory yields a model iff `A`, every `(k, u)` transition
slice, `D`, and `E` are stochastic. -/
theorem model_indexed_iff_curry {S O K U : Type} [Fintype S] [Fintype O]
    [Fintype K] [Fintype U]
    (lS : Listing S) (lO : Listing O) (lKU : Listing (K × U))
    (θ : Payload S O (K × U) ratArith) :
    Model θ.toStructure (stochTheory S O (K × U) ℚ lS lO lKU) ↔
      IsKernel θ.A ∧ (∀ k u, IsKernel (fun s' s => θ.B s' s (k, u))) ∧
        IsLaw θ.D ∧ IsLaw θ.E := by
  rw [model_stochTheory_iff_stochastic]
  exact ⟨fun h => ⟨h.likelihood, fun k u => h.transition (k, u), h.initial, h.habit⟩,
    fun ⟨hA, hB, hD, hE⟩ => ⟨hA, fun ⟨k, u⟩ => hB k u, hD, hE⟩⟩

end CategoricalGnn.ManySorted.Generative
