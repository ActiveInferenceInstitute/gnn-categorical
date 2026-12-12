module

public import Mathlib.ModelTheory.Basic

/-!
# Hard coding over an arbitrary single-sorted first-order language

Generalization of `HardCoding.lean` to Mathlib's `FirstOrder.Language`, which is
single-sorted but has operations and relations of every arity (constants are the
operations of arity zero).  It is the single-sorted case of `prop:hardcode` in
`docs/manuscript/02_background.md`; the manuscript's multi-sorted signatures are not covered.

For structures `M`, `N` and a map `c : M → N`, the four axiom families are closure,
distinctness, tables (for every operation symbol) and predicate rows (for every relation
symbol).  They hold exactly when `c` is the underlying function of an `L.Equiv`.
-/

@[expose] public section

namespace CategoricalGnn

open FirstOrder FirstOrder.Language

universe u v w w'

variable {L : Language.{u, v}} {M : Type w} {N : Type w'} [L.Structure M] [L.Structure N]

/-- The four axiom families of the hard coding of `M`, for `N` with constants `c a`:
closure, distinctness, tables for every operation symbol, and predicate rows for every
relation symbol.  The tables say `f_N (c ∘ x) = c (f_M x)` and the rows say
`R_N (c ∘ x) ↔ R_M x` for every tuple `x` of elements of `M`.  Compare `eq:hardcode`
in the manuscript. -/
structure LHardCoding (L : Language.{u, v}) (M : Type w) (N : Type w') [L.Structure M]
    [L.Structure N] (c : M → N) : Prop where
  /-- Closure: every element of `N` is named by a constant. -/
  closure : ∀ y, ∃ a, y = c a
  /-- Distinctness: different elements of `M` have different constants. -/
  distinct : Function.Injective c
  /-- Tables for every operation symbol, constants included (arity zero). -/
  tables : ∀ {n} (f : L.Functions n) (x : Fin n → M),
    Structure.funMap f (c ∘ x) = c (Structure.funMap f x)
  /-- Predicate rows for every relation symbol. -/
  preds : ∀ {n} (r : L.Relations n) (x : Fin n → M),
    Structure.RelMap r (c ∘ x) ↔ Structure.RelMap r x

/-- From the four axiom families to an `L.Equiv` (forward direction of `prop:hardcode`
for an arbitrary single-sorted language): the equivalence is built from closure and
distinctness, and the homomorphism fields come from the tables and predicate rows. -/
noncomputable def LHardCoding.toEquiv {c : M → N} (h : LHardCoding L M N c) : L.Equiv M N :=
  { Equiv.ofBijective c
      ⟨h.distinct, fun y => by
        obtain ⟨a, ha⟩ := h.closure y
        exact ⟨a, ha.symm⟩⟩ with
    map_fun' := fun f x => (h.tables f x).symm
    map_rel' := fun r x => h.preds r x }

/-- The `L.Equiv` produced by `LHardCoding.toEquiv` has `c` as underlying function. -/
theorem LHardCoding.coe_toEquiv {c : M → N} (h : LHardCoding L M N c) :
    ⇑h.toEquiv = c :=
  rfl

/-- Converse direction of `prop:hardcode` for an arbitrary single-sorted language: the
underlying function of an `L.Equiv` satisfies closure, distinctness, tables and
predicate rows. -/
theorem LHardCoding.of_equiv (e : L.Equiv M N) : LHardCoding L M N e where
  closure y := ⟨e.symm y, (e.apply_symm_apply y).symm⟩
  distinct := e.injective
  tables f x := (e.map_fun f x).symm
  preds r x := e.map_rel r x

/-- Models of the hard coding over an arbitrary single-sorted language: `N` with
constants `c` satisfies closure, distinctness, tables and predicate rows if and only if
`c` is the underlying function of an `L.Equiv` from `M` to `N`. -/
theorem lHardCoding_iff {c : M → N} :
    LHardCoding L M N c ↔ ∃ e : L.Equiv M N, ⇑e = c :=
  ⟨fun h => ⟨h.toEquiv, h.coe_toEquiv⟩, fun ⟨e, he⟩ => he ▸ LHardCoding.of_equiv e⟩

end CategoricalGnn
