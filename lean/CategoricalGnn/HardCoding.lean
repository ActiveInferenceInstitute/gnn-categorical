module

public import Mathlib.Logic.Equiv.Defs
public import Mathlib.Logic.Function.Defs

/-!
# Hard coding a finite structure: concrete single-sorted form

Formal counterpart of `prop:hardcode` in `docs/manuscript/02_background.md` (the hard-coding
presentation `eq:hardcode`) and of `hardcode.py`.

Scope: a single sort, one unary operation `f` and one unary predicate `P`.  A structure
`N` on `β` with a constant assignment `c : α → β` satisfies the four axiom families
of the hard coding of `M` (closure, distinctness, tables, predicate rows) exactly when
`c` is an isomorphism of structures.  The manuscript's `M` is a *finite* structure so
that the closure axiom is a finite disjunction; the semantic equivalence proved here
does not use finiteness, and `α` is an arbitrary type.  Several sorts, operations of
other arities and many predicates are covered, for an arbitrary language, in
`HardCodingLanguage.lean`.
-/

@[expose] public section

namespace CategoricalGnn

universe u v

/-- A structure with one sort `α`, one unary operation `f` and one unary predicate `P`. -/
structure Struct1 (α : Type u) where
  /-- The unary operation. -/
  f : α → α
  /-- The unary predicate. -/
  P : α → Prop

namespace Struct1

variable {α : Type u} {β : Type v}

/-- An isomorphism of `Struct1` structures: a bijection that commutes with the
operation and preserves and reflects the predicate. -/
structure Iso (M : Struct1 α) (N : Struct1 β) where
  /-- The underlying bijection. -/
  toEquiv : α ≃ β
  /-- The bijection commutes with the operation. -/
  map_f : ∀ a, toEquiv (M.f a) = N.f (toEquiv a)
  /-- The bijection preserves and reflects the predicate. -/
  map_P : ∀ a, M.P a ↔ N.P (toEquiv a)

/-- The four axiom families of the hard coding of `M`, for a structure `N` with the
constant `c a : β` for each `a : α` (manuscript `eq:hardcode`):
closure (`∀ y, ∃ a, y = c a`), distinctness (`c` injective), tables
(`f_N (c a) = c (f a)`) and predicate rows (`P a ↔ P_N (c a)`; a true row is the
sequent `⊤ ⊢ P(c a)` and a false row is `P(c a) ⊢ ⊥`). -/
structure HardCoding (M : Struct1 α) (N : Struct1 β) (c : α → β) : Prop where
  /-- Closure: every element of `N` is named by a constant. -/
  closure : ∀ y, ∃ a, y = c a
  /-- Distinctness: different elements of `M` have different constants. -/
  distinct : Function.Injective c
  /-- Tables: the operation of `N` acts on constants as the operation of `M`. -/
  tables : ∀ a, N.f (c a) = c (M.f a)
  /-- Predicate rows: a constant satisfies `P_N` exactly when its element satisfies `P`. -/
  preds : ∀ a, M.P a ↔ N.P (c a)

/-- From the four axiom families to an isomorphism: the bijection built from closure and
distinctness, with the two compatibility fields from tables and predicate rows
(the forward direction of `prop:hardcode`). -/
noncomputable def HardCoding.toIso {M : Struct1 α} {N : Struct1 β} {c : α → β}
    (h : HardCoding M N c) : Iso M N where
  toEquiv := Equiv.ofBijective c
    ⟨h.distinct, fun y => by
      obtain ⟨a, ha⟩ := h.closure y
      exact ⟨a, ha.symm⟩⟩
  map_f a := (h.tables a).symm
  map_P := h.preds

/-- The isomorphism produced by `HardCoding.toIso` has `c` as its underlying function. -/
theorem HardCoding.coe_toIso {M : Struct1 α} {N : Struct1 β} {c : α → β}
    (h : HardCoding M N c) : ⇑h.toIso.toEquiv = c :=
  rfl

/-- The converse direction of `prop:hardcode`: the underlying function of an isomorphism
satisfies closure, distinctness, tables and predicate rows. -/
theorem Iso.hardCoding {M : Struct1 α} {N : Struct1 β} (e : Iso M N) :
    HardCoding M N e.toEquiv where
  closure y := ⟨e.toEquiv.symm y, (e.toEquiv.apply_symm_apply y).symm⟩
  distinct := e.toEquiv.injective
  tables a := (e.map_f a).symm
  preds := e.map_P

/-- Models of the hard coding (manuscript `prop:hardcode`, single-sorted case with one
unary operation and one unary predicate): `N` with constants `c` satisfies closure,
distinctness, tables and predicate rows if and only if `c` is the underlying function of
an isomorphism from `M` to `N`. -/
theorem hardCoding_iff {M : Struct1 α} {N : Struct1 β} {c : α → β} :
    HardCoding M N c ↔ ∃ e : Iso M N, ⇑e.toEquiv = c :=
  ⟨fun h => ⟨h.toIso, h.coe_toIso⟩, fun ⟨e, he⟩ => he ▸ e.hardCoding⟩

end Struct1

end CategoricalGnn
