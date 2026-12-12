module

public import CategoricalGnn.EvaluationTranslation

/-!
# The stochastic theory and the Markov category of finite rational stochastic matrices

Counterpart of issue 27: the claims register lists "a model of the stochastic theory is
a diagram in the Markov category of finite stochastic matrices" as an analogy. This file
turns the object-level half of that analogy into a checked statement, for a single state
factor over the rationals.

Read a morphism `X → Y` of the category of finite sets and rational stochastic matrices
as `K : Y → X → ℚ` with `IsKernel K` (`Evaluation.lean`): each column, indexed by the
source `x`, is a probability vector over the target. Composition is `comp`, and `push`
is a morphism applied to a global element.

* `isLaw_iff_isKernel_unit`: `IsLaw p` holds exactly when `fun s _ => p s` is a kernel out
  of the one-point set, i.e. exactly when `p` is a morphism `1 → S`. Reads the initial law
  `D` and the habit `E` as morphisms out of the terminal object.
* `model_stochTheory_iff_stochastic`: a tensor assignment, over the rationals, models the
  stochastic theory exactly when its likelihood, every action slice of its transition, its
  initial law and its habit are morphisms `A : S → O`, `B u : S → S` and `D, E : 1 → ·` of
  this category — `isStochastic_rat_iff` composed with `model_stochTheory_iff`, re-read
  without reindexing: a model of the stochastic theory *is* such a tuple of morphisms.
* `Payload.predict_eq_push`, `reduct_p_eq_push`: the predicted outcome values, and the
  evaluation reduct's interpretation of `p`, are the composite `D ; A`.
* `predict_push_B`: one-step prediction after an action `u` -- push `D` through the
  action's transition slice and then through the likelihood -- equals prediction through
  the single composite kernel `comp (B u) A`, i.e. `D ; B u ; A`.

Scope: this is the bijection on objects and the two composite-equals-push-forward
statements the issue's "Done when" asks for, not a packaged category. There is no
`CategoryTheory.Category` instance (no proved associativity/identity laws beyond what
`push_push`/`comp` already give pointwise), no symmetric monoidal structure, no copy or
discard morphisms, and no statement that the reduct is a functor between categories. That
the correspondence is one of *Markov* categories specifically -- not just categories of
stochastic matrices -- stays an analogy, as does the factorized (multi-factor) version,
which `markov.py`/`diagrams.py` already check in Python.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Generative

variable {S O U : Type} [Fintype S] [Fintype O] [Fintype U]
  (lS : Listing S) (lO : Listing O) (lU : Listing U)

/-- A law is exactly a kernel out of the one-point set: `IsLaw p` holds exactly when
`fun s _ => p s` is column-stochastic, i.e. exactly when `p` is a morphism `1 → S` of the
category of finite sets and rational stochastic matrices. -/
theorem isLaw_iff_isKernel_unit (p : S → ℚ) :
    IsLaw p ↔ IsKernel (fun (s : S) (_ : Unit) => p s) :=
  ⟨fun h => ⟨fun s _ => h.nonneg s, fun _ => h.sum_eq_one⟩,
    fun h => ⟨fun s => h.nonneg s (), h.sum_eq_one ()⟩⟩

/-- A tensor assignment, over the rationals, models the stochastic theory exactly when
its likelihood, every action slice of its transition, its initial law and its habit are
morphisms of the category of finite sets and rational stochastic matrices: `θ.A : S → O`,
`fun n p => θ.B n p u : S → S` for every `u`, and `θ.D, θ.E : 1 → ·` in the sense of
`isLaw_iff_isKernel_unit`. The bijection-on-objects half of the correspondence with the
Markov category: a model of the single-factor stochastic theory *is* such a tuple, with
no reindexing of its data. -/
theorem model_stochTheory_iff_stochastic (θ : Payload S O U ratArith) :
    Model θ.toStructure (stochTheory S O U ℚ lS lO lU) ↔ Stochastic θ.A θ.B θ.D θ.E :=
  (model_stochTheory_iff lS lO lU θ).trans (isStochastic_rat_iff lS lO lU θ)

variable (θ : Payload S O U ratArith)

/-- `ratArith.R` is `ℚ` by `rfl`, but as a projection of a plain `def` it is not unfolded
during instance search; register the instance explicitly so `push`, `comp` and `predict`
(stated for an arbitrary `CommSemiring`) apply to `ratArith.R`-valued data below. -/
local instance : CommSemiring ratArith.R := inferInstanceAs (CommSemiring ℚ)

omit [Fintype O] [Fintype U] in
/-- The predicted outcome values, computed in the rationals, are the push-forward of the
initial law through the likelihood: the composite `D ; A` of the Markov category. -/
theorem Payload.predict_eq_push (o : O) : θ.predict lS o = push θ.A θ.D o :=
  ratArith_total lS fun s => θ.A o s * θ.D s

omit [Fintype O] [Fintype U] in
/-- The evaluation reduct's interpretation of `p` is the composite `D ; A`. -/
theorem reduct_p_eq_push (x : Unit → O) :
    ((evalTr ℚ lS).reduct θ.toStructure).fn (.inl LOp.p) x = push θ.A θ.D (x ()) :=
  (reduct_p lS θ x).trans (θ.predict_eq_push lS (x ()))

omit [Fintype O] [Fintype U] in
/-- One-step prediction after action `u`: pushing the initial law forward through the
action's transition slice and then predicting through the likelihood equals predicting
through their composite, the single kernel `comp (fun n p => θ.B n p u) θ.A`. Read as
`D ; B u ; A` of the Markov category, computed either by composing kernels first or by
pushing forward in two steps. -/
theorem predict_push_B (u : U) :
    predict θ.A (push (fun n p => θ.B n p u) θ.D) =
      predict (comp (fun n p => θ.B n p u) θ.A) θ.D :=
  predict_push θ.A (fun n p => θ.B n p u) θ.D

end CategoricalGnn.ManySorted.Generative
