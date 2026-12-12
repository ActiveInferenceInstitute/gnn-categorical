module

public import CategoricalGnn.ManySorted
public import Mathlib.Logic.Equiv.Basic

/-!
# Instances of a free schema, with path equations and their morphisms

Counterpart of the schema theorem (Theorem 3.1 of arXiv:2604.15100): a schema is a type
of objects, a type of arrows and source and target maps; an instance assigns a type to
each object and a function to each arrow.  A model of the schema theory is a many-sorted
structure with one sort per object and one unary operation symbol per arrow, together
with one equational sequent per path equation the schema is given.

* `instanceEquivModel`: the object-level part, for a schema with no equations, as an
  equivalence of types (close to definitional).
* `sig`, `instanceEquivStructure`: the same data read as a `ManySorted.Structure` for the
  schema's many-sorted signature, in `Type 0`.
* `Path`, `PathEq`, `theoryOf`, `model_theoryOf_iff`, `instanceEquivModelWithEquations`:
  instances satisfying a set of path equations correspond to models of the many-sorted
  theory those equations generate.
* `InstHom`, `instHomEquivHom`: homomorphisms of instances (maps on every carrier making
  every arrow's square commute) correspond, as a bijection on hom-sets, to homomorphisms
  of the corresponding many-sorted structures.

Scope: equations are between paths sharing a source and target, not arbitrary coherent
sequents; the equation and morphism statements are for `Ob` and `Ar` in `Type 0`, so they
are sorts and operations of a `ManySorted.Signature`, and for `w := 0` likewise. The
bijection on hom-sets is the "weaker and cheaper target" the schema theorem's morphism
half allows; there is no packaged `CategoryTheory.Equivalence` of categories, no free
category on the schema modulo its equations, and no statement that every homomorphism of
many-sorted structures for `sig Q` comes from one of instances (it does, by
`instHomEquivHom`, but this is not phrased as functoriality of an equivalence of
categories).
-/

@[expose] public section

namespace CategoricalGnn

universe u v w

/-- A free schema: objects, arrows, and source and target of each arrow. -/
structure Schema where
  /-- The type of objects (sorts of the schema theory). -/
  Ob : Type u
  /-- The type of arrows (unary operation symbols of the schema theory). -/
  Ar : Type v
  /-- Source object of an arrow. -/
  src : Ar → Ob
  /-- Target object of an arrow. -/
  tgt : Ar → Ob

namespace Schema

variable (Q : Schema.{u, v})

/-- An instance of the schema as relational-database data: a type for each object and a
function for each arrow, from the type of its source to the type of its target. -/
structure Instance where
  /-- The set assigned to each object. -/
  carrier : Q.Ob → Type w
  /-- The function assigned to each arrow. -/
  map : (a : Q.Ar) → carrier (Q.src a) → carrier (Q.tgt a)

/-- A many-sorted structure for the schema theory: an interpretation of each sort and
of each unary operation symbol `a : src a → tgt a`.  The two fields are written as the
interpretation of a signature, with the operation symbol's arity and result sort read
off the schema, rather than as a copy of `Instance`'s fields. -/
structure ModelOfTheory where
  /-- Interpretation of each sort. -/
  sort : Q.Ob → Type w
  /-- Interpretation of each operation symbol, as a function on tuples of length one. -/
  op : (a : Q.Ar) → (Unit → sort (Q.src a)) → sort (Q.tgt a)

/-- Instances and models of the equation-free schema theory are equivalent as types.
This is the object-level part of the schema theorem for a schema without equations
(a one-element tuple of arguments is the same as one argument). -/
def instanceEquivModel : Instance.{u, v, w} Q ≃ ModelOfTheory.{u, v, w} Q where
  toFun I := ⟨I.carrier, fun a x => I.map a (x ())⟩
  invFun M := ⟨M.sort, fun a x => M.op a fun _ => x⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-! ## Equations and morphisms, for a schema with objects and arrows in `Type 0` -/

section Equations

variable {Q : Schema.{0, 0}}

/-- The many-sorted signature of a schema: one sort per object, one unary operation per
arrow, no predicates. -/
abbrev sig (Q : Schema.{0, 0}) : ManySorted.Signature where
  Sorts := Q.Ob
  Ops := Q.Ar
  arity _ := Unit
  dom a _ := Q.src a
  cod := Q.tgt
  Preds := Empty
  predArity p := Empty.elim p
  predDom p := Empty.elim p

/-- Instances of the schema read as a many-sorted structure for `sig Q`: the carrier is
unchanged, and the one-tuple argument of the structure's unary operation is the schema's
single argument. The equation-free half of `instanceEquivModel`, with the result read as
a genuine `ManySorted.Structure` rather than the ad hoc `ModelOfTheory`. -/
def instanceEquivStructure : Instance.{0, 0, 0} Q ≃ ManySorted.Structure (sig Q) where
  toFun I := ⟨I.carrier, fun a x => I.map a (x ()), fun p => Empty.elim p⟩
  invFun M := ⟨M.carrier, fun a x => M.fn a fun _ => x⟩
  left_inv _ := rfl
  right_inv M := by
    cases M with
    | mk carrier fn rel =>
      show ManySorted.Structure.mk carrier (fun a x => fn a fun _ => x ())
          (fun p => Empty.elim p) = ManySorted.Structure.mk carrier fn rel
      have hfn : (fun a x => fn a fun _ => x ()) = fn := rfl
      have hrel : (fun p : Empty => Empty.elim p) = rel := funext fun p => Empty.elim p
      rw [hfn, hrel]

/-- A path of composable arrows from `a` to `b`. -/
inductive Path (Q : Schema.{0, 0}) : Q.Ob → Q.Ob → Type
  /-- The empty path at an object. -/
  | nil (a : Q.Ob) : Path Q a a
  /-- An arrow followed by a path from its target. -/
  | cons {b : Q.Ob} (a : Q.Ar) (p : Path Q (Q.tgt a) b) : Path Q (Q.src a) b

namespace Path

/-- Evaluation of a path on an instance, by composing the functions of its arrows. -/
def evalOn (I : Instance Q) : {a b : Q.Ob} → Path Q a b → I.carrier a → I.carrier b
  | _, _, nil a, x => x
  | _, _, cons a p, x => p.evalOn I (I.map a x)

/-- The term reading a path as a composite of the schema's unary operations, applied to
the single variable of the path's source sort. -/
def toTerm : {a b : Q.Ob} → Path Q a b → ManySorted.Term (sig Q) (fun _ : Unit => a) b
  | _, _, nil a => .var ()
  | _, _, cons a p => p.toTerm.subst fun _ => .app a fun _ => .var ()

theorem eval_toTerm (I : Instance Q) {a b : Q.Ob} (p : Path Q a b) (x : I.carrier a) :
    p.toTerm.eval (instanceEquivStructure I) (fun _ : Unit => x) = p.evalOn I x := by
  induction p with
  | nil a => rfl
  | cons a p ih =>
    show (p.toTerm.subst fun _ => ManySorted.Term.app a fun _ => ManySorted.Term.var ()).eval
        (instanceEquivStructure I) (fun _ : Unit => x) = p.evalOn I (I.map a x)
    rw [ManySorted.Term.eval_subst (instanceEquivStructure I)
        (fun _ : Unit => ManySorted.Term.app a fun _ : Unit => ManySorted.Term.var ())
        (fun _ : Unit => x) p.toTerm]
    exact ih (I.map a x)

end Path

/-- An equation between two paths with the same source and target. -/
structure PathEq (Q : Schema.{0, 0}) where
  /-- The shared source of both paths. -/
  src : Q.Ob
  /-- The shared target of both paths. -/
  tgt : Q.Ob
  /-- The left-hand path. -/
  left : Path Q src tgt
  /-- The right-hand path. -/
  right : Path Q src tgt

namespace PathEq

/-- An instance satisfies a path equation when the two paths agree as functions on the
instance's carrier of the shared source. -/
def Satisfied (I : Instance Q) (e : PathEq Q) : Prop :=
  ∀ x : I.carrier e.src, e.left.evalOn I x = e.right.evalOn I x

/-- The equational sequent of a path equation, in the many-sorted signature of the
schema: an unconditional equation in the context of one variable of the shared source
sort. -/
def toSequent (e : PathEq Q) : ManySorted.Sequent (sig Q) where
  V := Unit
  ctx _ := e.src
  hyp := .top
  concl := .eq e.left.toTerm e.right.toTerm

end PathEq

/-- The many-sorted theory of a schema with a set of path equations: one sort per object,
one unary operation per arrow (via `sig Q`), and one equational sequent per path
equation. -/
def theoryOf (E : Set (PathEq Q)) : ManySorted.Theory (sig Q) :=
  PathEq.toSequent '' E

/-- An instance satisfies every equation in `E` exactly when it is a model, as a
`sig Q`-structure, of the theory those equations generate. The equation half of the
schema theorem (Theorem 3.1 of arXiv:2604.15100), at the level of satisfaction. -/
theorem model_theoryOf_iff (I : Instance Q) (E : Set (PathEq Q)) :
    ManySorted.Model (instanceEquivStructure I) (theoryOf E) ↔ ∀ e ∈ E, e.Satisfied I := by
  constructor
  · intro h e he x
    have hsat := h (e.toSequent) ⟨e, he, rfl⟩ (fun _ => x) trivial
    have hl := e.left.eval_toTerm I x
    have hr := e.right.eval_toTerm I x
    exact hl ▸ hr ▸ hsat
  · rintro h q ⟨e, he, rfl⟩ ρ _
    show e.left.toTerm.eval (instanceEquivStructure I) ρ =
      e.right.toTerm.eval (instanceEquivStructure I) ρ
    have hl := e.left.eval_toTerm I (ρ ())
    have hr := e.right.eval_toTerm I (ρ ())
    exact hl.trans ((h e he (ρ ())).trans hr.symm)

/-- Instances satisfying a set of path equations correspond, bijectively, to models of
the many-sorted theory those equations generate. The object-level part of the schema
theorem (Theorem 3.1 of arXiv:2604.15100) with equations, for set-valued instances. -/
def instanceEquivModelWithEquations (E : Set (PathEq Q)) :
    {I : Instance Q // ∀ e ∈ E, e.Satisfied I} ≃
      {M : ManySorted.Structure (sig Q) // ManySorted.Model M (theoryOf E)} :=
  instanceEquivStructure.subtypeEquiv fun I => (model_theoryOf_iff I E).symm

/-! ## Morphisms -/

/-- A homomorphism of instances: a map on every carrier making every arrow's square
commute. The natural-transformation half of the schema theorem's morphism statement,
read directly on `Instance`'s own data rather than through a functor out of a free
category on the schema. -/
structure InstHom (I J : Instance Q) where
  /-- The map on each carrier. -/
  toFun : (o : Q.Ob) → I.carrier o → J.carrier o
  /-- Every arrow's square commutes. -/
  naturality : ∀ (a : Q.Ar) (x : I.carrier (Q.src a)),
    toFun (Q.tgt a) (I.map a x) = J.map a (toFun (Q.src a) x)

namespace InstHom

theorem ext {I J : Instance Q} {h h' : InstHom I J}
    (e : ∀ o x, h.toFun o x = h'.toFun o x) : h = h' := by
  cases h with
  | mk t _ =>
    cases h' with
    | mk t' _ =>
      have ht : t = t' := funext fun o => funext (e o)
      subst ht
      rfl

end InstHom

/-- Homomorphisms of instances correspond, bijectively, to homomorphisms of the
corresponding many-sorted structures. The morphism half of the schema theorem (Theorem
3.1 of arXiv:2604.15100), for set-valued instances, as a bijection on hom-sets (the
"weaker and cheaper target" of stating this without packaging a
`CategoryTheory.Equivalence`). -/
def instHomEquivHom (I J : Instance Q) :
    InstHom I J ≃ ManySorted.Hom (instanceEquivStructure I) (instanceEquivStructure J) where
  toFun h :=
    { toFun := h.toFun
      map_fn := fun a x => h.naturality a (x ())
      map_rel := fun p => Empty.elim p }
  invFun h :=
    { toFun := h.toFun
      naturality := fun a x => h.map_fn a fun _ => x }
  left_inv _ := InstHom.ext fun _ _ => rfl
  right_inv _ := ManySorted.Hom.ext fun _ _ => rfl

end Equations

end Schema

end CategoricalGnn
