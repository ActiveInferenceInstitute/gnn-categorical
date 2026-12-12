module

public import CategoricalGnn.Factorized

/-!
# The description of a bound file and its reading in the layout

The package binds every tensor axis of a factorized GNN file to an index sort.  What the
binding produces is a **description**: how many state factors and likelihoods the file has,
the size of each factor, of each likelihood's outcome sort and of each factor's control,
which factors each likelihood reads, and which factors have a habit.  `BoundDesc` is that
description as a Lean structure, and `BoundDesc.Tensors` is a rational tensor for every
slot the description names.

* `Tensors.Lawful`: what the package checks of a bound file over the rationals, tensor by
  tensor: each likelihood is a law over outcomes for each state of the factors it reads,
  each transition a law over next states for each previous state and action, each prior a
  law, and each habit that the file has a law.
* `Tensors.payload`: the tensors read as a tensor assignment of the layout of
  `Factorized.lean`, a likelihood over some of the factors being read through the
  restriction of a joint state to those factors.
* `model_payload_iff`: when every factor has a state, the payload is a model of the
  layout's stochastic theory exactly when the tensors are lawful.

`BoundExamples.lean` holds the descriptions of the example files, written by the package
from its own binding.

What is stated here starts from the description.  That the binding program produces the
description from the text of a file, by matching names and the `Connections` section, is a
property of that program and is not stated.  The description covers files in which every
state factor has a transition tensor and a prior.  A transition without an action axis is a
control of size one.  A habit belongs to a control, and the description records it for each
factor that has that control.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized

open CategoricalGnn.ManySorted
open CategoricalGnn.ManySorted.Generative (Arithmetic Listing ratArith ratArith_total)
open Finset

/-- The description of a bound factorized file. -/
structure BoundDesc where
  /-- The number of state factors. -/
  nF : ℕ
  /-- The number of likelihood tensors. -/
  nM : ℕ
  /-- The size of each state factor. -/
  sS : Fin nF → ℕ
  /-- The size of the outcome sort of each likelihood. -/
  sO : Fin nM → ℕ
  /-- The size of the control of each factor, and one when its transition has no action
  axis. -/
  sU : Fin nF → ℕ
  /-- Whether a likelihood reads a factor. -/
  reads : Fin nM → Fin nF → Bool
  /-- Whether the control of a factor has a habit. -/
  habit : Fin nF → Bool

namespace BoundDesc

variable (d : BoundDesc)

/-- The states of the factors that a likelihood reads. -/
abbrev Part (m : Fin d.nM) : Type :=
  (f : { f : Fin d.nF // d.reads m f = true }) → Fin (d.sS f.1)

/-- A rational tensor for every slot of a description. -/
structure Tensors where
  /-- The likelihood of `m`, over an outcome and a state of each factor it reads. -/
  A : (m : Fin d.nM) → Fin (d.sO m) → d.Part m → ℚ
  /-- The transition of `f`, ordered `(next, previous, action)`. -/
  B : (f : Fin d.nF) → Fin (d.sS f) → Fin (d.sS f) → Fin (d.sU f) → ℚ
  /-- The preferences of `m`. -/
  C : (m : Fin d.nM) → Fin (d.sO m) → ℚ
  /-- The prior of `f`. -/
  D : (f : Fin d.nF) → Fin (d.sS f) → ℚ
  /-- The habit of the control of `f`. -/
  E : (f : Fin d.nF) → Fin (d.sU f) → ℚ

variable {d}

/-- What the package checks of a bound file over the rationals, tensor by tensor.  The
preferences are not constrained, and neither is the habit slot of a factor without a
habit. -/
structure Tensors.Lawful (t : d.Tensors) : Prop where
  /-- Each likelihood is a law over outcomes, for each state of the factors it reads. -/
  A : ∀ m x, (∀ o, 0 ≤ t.A m o x) ∧ ∑ o, t.A m o x = 1
  /-- Each transition is a law over next states. -/
  B : ∀ f p u, (∀ n, 0 ≤ t.B f n p u) ∧ ∑ n, t.B f n p u = 1
  /-- Each prior is a law. -/
  D : ∀ f, (∀ s, 0 ≤ t.D f s) ∧ ∑ s, t.D f s = 1
  /-- Each habit that the file has is a law. -/
  E : ∀ f, d.habit f = true → (∀ u, 0 ≤ t.E f u) ∧ ∑ u, t.E f u = 1

/-- The tensors of a bound file as a tensor assignment of the layout: a likelihood is read
through the restriction of a joint state to the factors it reads. -/
def Tensors.payload (t : d.Tensors) :
    Payload (fun f : Fin d.nF => Fin (d.sS f)) (fun m : Fin d.nM => Fin (d.sO m))
      (fun f : Fin d.nF => Fin (d.sU f)) ratArith where
  A := liftA (fun m => restrict fun f => d.reads m f = true) t.A
  B := t.B
  C := t.C
  D := t.D
  E := t.E

/-- The stochastic theory of the layout for a description: the habit predicate is the one
the description records, and each unit sum is folded in the index order. -/
abbrev stoch (d : BoundDesc) :=
  stochTheory (fun f : Fin d.nF => Fin (d.sS f)) (fun m : Fin d.nM => Fin (d.sO m))
    (fun f : Fin d.nF => Fin (d.sU f)) ℚ (fun f => Listing.fin (d.sS f))
    (fun m => Listing.fin (d.sO m)) (fun f => Listing.fin (d.sU f)) fun f => d.habit f = true

/-- The reading of a bound file.  When every state factor has a state, the tensors of a
description, read in the layout, are a model of the layout's stochastic theory exactly when
they are lawful tensor by tensor. -/
theorem model_payload_iff (hpos : ∀ f, 0 < d.sS f) (t : d.Tensors) :
    Model t.payload.toStructure d.stoch ↔ t.Lawful := by
  have : ∀ f : Fin d.nF, Nonempty (Fin (d.sS f)) := fun f => ⟨⟨0, hpos f⟩⟩
  have hπ : ∀ m : Fin d.nM, Function.Surjective
      (restrict (S := fun f : Fin d.nF => Fin (d.sS f)) fun f => d.reads m f = true) :=
    fun m => restrict_surjective _
  refine (model_stochTheory_liftA_iff (𝔸 := ratArith) _ hπ t.A t.B t.C t.D t.E _ _ _ _).trans ?_
  constructor
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩
    exact ⟨fun m x => ⟨fun o => h1 m o x, (ratArith_total _ _).symm.trans (h2 m x)⟩,
      fun f p u => ⟨fun n => h3 f n p u, (ratArith_total _ _).symm.trans (h4 f p u)⟩,
      fun f => ⟨h5 f, (ratArith_total _ _).symm.trans (h6 f)⟩,
      fun f hf => ⟨h7 f hf, (ratArith_total _ _).symm.trans (h8 f hf)⟩⟩
  · intro h
    exact ⟨fun m o x => (h.A m x).1 o, fun m x => (ratArith_total _ _).trans (h.A m x).2,
      fun f n p u => (h.B f p u).1 n, fun f p u => (ratArith_total _ _).trans (h.B f p u).2,
      fun f => (h.D f).1, fun f => (ratArith_total _ _).trans (h.D f).2,
      fun f hf => (h.E f hf).1, fun f hf => (ratArith_total _ _).trans (h.E f hf).2⟩

end BoundDesc

end CategoricalGnn.ManySorted.Factorized
