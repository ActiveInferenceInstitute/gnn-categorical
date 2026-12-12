module

public import Mathlib.Data.Set.Image
public import Mathlib.Data.Fintype.Basic
public import Mathlib.Logic.Equiv.Defs

/-!
# Many-sorted coherent logic: satisfaction, fibers and hard coding

Mathlib's `FirstOrder.Language` has one sort and its language maps send symbols to
symbols.  The manuscript works with many-sorted signatures, coherent sequents in a typed
context, and translations that send an operation symbol to a *defined term* and a
predicate symbol to a *formula*.  This file states that setting directly and proves the
manuscript's lemma and corollaries in it.

* `Signature`, `Term`, `Formula`, `Sequent`, `Theory`: many-sorted coherent syntax.  A
  context is a type of variables with a sort for each; formulas are built from equations,
  predicates, `⊤`, `⊥`, `∧`, `∨` and `∃`.
* `Structure`, `Term.eval`, `Formula.Realize`, `Sequent.Satisfied`, `Model`: semantics.
* `Translation`, `Translation.reduct`: translations into defined terms and the reduct
  `ι* M` of a structure along one.
* `satisfaction`, `satisfaction_theory`: `lem:satisfaction` of
  `docs/manuscript/02_background.md`, `ι* M ⊨ q ↔ M ⊨ ι(q)`.
* `fiber_model_iff`: `cor:fiber`, `M ⊨ T' ∪ ι(T) ↔ M ⊨ T' ∧ ι* M ⊨ T`.
* `HardCoding`, `hardCoding_iff`: `prop:hardcode`, the four axiom families hold exactly
  when the constants are the components of an isomorphism.
* `hardCodingTheory`, `model_hardCodingTheory_iff`: the same proposition for the
  hard-coding axioms as a coherent theory over the signature with a constant for every
  element, when every carrier is finite.
* `hardCodingTheoryOn`, `model_hardCodingTheoryOn_iff`: the hard-coding axioms with table
  rows for a chosen set of operations only.
* `hardCoding_categorical`: `cor:categorical`.
* `model_iff_of_hardCoding`, `exists_hardCoding_model_iff`: `cor:unique`.
* `Structure.withSelf`, `iso_withSelf_iff`: a structure with every constant denoting itself,
  and `prop:hardcode` as an isomorphism of structures with constants.
* `model_hardCodingTheory_union_iff`, `hardCodingTheory_union_categorical`: the models of
  `HC(M)` together with any theory, and the one isomorphism between any two of them
  (`cor:unique`, second statement, in general).

* `Hom`, `Translation.reductHom`, `reductHom_id`, `reductHom_comp`: homomorphisms of
  structures and the reduct along a translation as a functor on them.

Carriers, variables and symbols live in `Type`; the manuscript's structures are sets.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted

/-! ## Syntax -/

/-- A many-sorted signature: sorts, operation symbols with a family of argument sorts and a
result sort, and predicate symbols with a family of argument sorts.  Argument positions are
indexed by a type, `Fin n` for `n` arguments; constants are the operations with no
argument positions. -/
structure Signature where
  /-- The sorts. -/
  Sorts : Type
  /-- The operation symbols. -/
  Ops : Type
  /-- The argument positions of an operation: `Fin n` for an operation of `n` arguments. -/
  arity : Ops → Type
  /-- The sort of each argument of an operation. -/
  dom : (f : Ops) → arity f → Sorts
  /-- The result sort of an operation. -/
  cod : Ops → Sorts
  /-- The predicate symbols. -/
  Preds : Type
  /-- The argument positions of a predicate. -/
  predArity : Preds → Type
  /-- The sort of each argument of a predicate. -/
  predDom : (p : Preds) → predArity p → Sorts

variable {L L' : Signature}

/-- Terms of sort `s` in the context `σ`, which gives every variable a sort. -/
inductive Term (L : Signature) {V : Type} (σ : V → L.Sorts) : L.Sorts → Type
  /-- A variable, at the sort the context gives it. -/
  | var (x : V) : Term L σ (σ x)
  /-- An operation applied to terms of its argument sorts. -/
  | app (f : L.Ops) (ts : (i : L.arity f) → Term L σ (L.dom f i)) : Term L σ (L.cod f)

/-- The context `σ` extended by one fresh variable of sort `s`. -/
def snoc {V S : Type} (σ : V → S) (s : S) : Option V → S
  | none => s
  | some x => σ x

/-- Coherent formulas in a context: equations, predicates, truth, falsity, conjunction,
disjunction and existential quantification over a sort. -/
inductive Formula (L : Signature) : {V : Type} → (V → L.Sorts) → Type 1
  /-- An equation between terms of one sort. -/
  | eq {V : Type} {σ : V → L.Sorts} {s : L.Sorts} (t u : Term L σ s) : Formula L σ
  /-- A predicate applied to terms of its argument sorts. -/
  | rel {V : Type} {σ : V → L.Sorts} (p : L.Preds)
      (ts : (i : L.predArity p) → Term L σ (L.predDom p i)) : Formula L σ
  /-- Truth. -/
  | top {V : Type} {σ : V → L.Sorts} : Formula L σ
  /-- Falsity. -/
  | bot {V : Type} {σ : V → L.Sorts} : Formula L σ
  /-- Conjunction. -/
  | and {V : Type} {σ : V → L.Sorts} (φ ψ : Formula L σ) : Formula L σ
  /-- Disjunction. -/
  | or {V : Type} {σ : V → L.Sorts} (φ ψ : Formula L σ) : Formula L σ
  /-- Existential quantification over the sort `s`. -/
  | ex {V : Type} {σ : V → L.Sorts} (s : L.Sorts) (φ : Formula L (snoc σ s)) : Formula L σ

/-- A coherent sequent `hyp ⊢ concl` in a context. -/
structure Sequent (L : Signature) where
  /-- The variables of the context. -/
  V : Type
  /-- The sort of each variable. -/
  ctx : V → L.Sorts
  /-- The hypothesis. -/
  hyp : Formula L ctx
  /-- The conclusion. -/
  concl : Formula L ctx

/-- A coherent theory: a set of sequents. -/
abbrev Theory (L : Signature) : Type 1 := Set (Sequent L)

/-! ## Semantics -/

/-- A structure for a many-sorted signature: a carrier for every sort, a function for
every operation and a relation for every predicate. -/
structure Structure (L : Signature) where
  /-- The carrier of each sort. -/
  carrier : L.Sorts → Type
  /-- The interpretation of each operation. -/
  fn : (f : L.Ops) → ((i : L.arity f) → carrier (L.dom f i)) → carrier (L.cod f)
  /-- The interpretation of each predicate. -/
  rel : (p : L.Preds) → ((i : L.predArity p) → carrier (L.predDom p i)) → Prop

/-- A valuation of the context `σ` in `M`: an element of the right carrier for every
variable. -/
abbrev Val (M : Structure L) {V : Type} (σ : V → L.Sorts) : Type :=
  (x : V) → M.carrier (σ x)

/-- The value of a term under a valuation. -/
def Term.eval (M : Structure L) {V : Type} {σ : V → L.Sorts} (ρ : Val M σ) :
    {s : L.Sorts} → Term L σ s → M.carrier s
  | _, .var x => ρ x
  | _, .app f ts => M.fn f fun i => (ts i).eval M ρ

/-- A valuation extended by a value for the fresh variable. -/
def snocVal (M : Structure L) {V : Type} {σ : V → L.Sorts} {s : L.Sorts} (ρ : Val M σ)
    (a : M.carrier s) : Val M (snoc σ s)
  | none => a
  | some x => ρ x

/-- Truth of a formula under a valuation. -/
def Formula.Realize (M : Structure L) :
    {V : Type} → {σ : V → L.Sorts} → Formula L σ → Val M σ → Prop
  | _, _, .eq t u, ρ => t.eval M ρ = u.eval M ρ
  | _, _, .rel p ts, ρ => M.rel p fun i => (ts i).eval M ρ
  | _, _, .top, _ => True
  | _, _, .bot, _ => False
  | _, _, .and φ ψ, ρ => φ.Realize M ρ ∧ ψ.Realize M ρ
  | _, _, .or φ ψ, ρ => φ.Realize M ρ ∨ ψ.Realize M ρ
  | _, _, .ex _ φ, ρ => ∃ a, φ.Realize M (snocVal M ρ a)

/-- `M` satisfies a sequent: every valuation of the context that makes the hypothesis
true makes the conclusion true. -/
def Sequent.Satisfied (M : Structure L) (q : Sequent L) : Prop :=
  ∀ ρ : Val M q.ctx, q.hyp.Realize M ρ → q.concl.Realize M ρ

/-- `M` is a model of a theory: it satisfies every sequent. -/
def Model (M : Structure L) (T : Theory L) : Prop :=
  ∀ q ∈ T, q.Satisfied M

theorem model_union_iff (M : Structure L) (T T' : Theory L) :
    Model M (T ∪ T') ↔ Model M T ∧ Model M T' :=
  ⟨fun h => ⟨fun q hq => h q (Or.inl hq), fun q hq => h q (Or.inr hq)⟩,
    fun h q hq => hq.elim (h.1 q) (h.2 q)⟩

theorem model_empty (M : Structure L) : Model M (∅ : Theory L) :=
  fun _ hq => hq.elim

theorem model_insert_iff (M : Structure L) (q : Sequent L) (T : Theory L) :
    Model M (insert q T) ↔ q.Satisfied M ∧ Model M T :=
  ⟨fun h => ⟨h q (Or.inl rfl), fun r hr => h r (Or.inr hr)⟩,
    fun h r hr => hr.elim (fun e => e ▸ h.1) (h.2 r)⟩

theorem model_singleton_iff (M : Structure L) (q : Sequent L) :
    Model M ({q} : Theory L) ↔ q.Satisfied M :=
  ⟨fun h => h q rfl, fun h _ hr => hr ▸ h⟩

/-! ## Substitution -/

section Subst

variable {V W : Type} {σ : V → L.Sorts} {τ : W → L.Sorts}

/-- Simultaneous substitution of terms for the variables of a term. -/
def Term.subst (θ : (x : V) → Term L τ (σ x)) : {s : L.Sorts} → Term L σ s → Term L τ s
  | _, .var x => θ x
  | _, .app f ts => .app f fun i => (ts i).subst θ

/-- Substitution lemma for terms. -/
theorem Term.eval_subst (M : Structure L) (θ : (x : V) → Term L τ (σ x)) (ρ : Val M τ)
    {s : L.Sorts} (t : Term L σ s) :
    (t.subst θ).eval M ρ = t.eval M fun x => (θ x).eval M ρ := by
  induction t with
  | var x => rfl
  | app f ts ih => exact congrArg (M.fn f) (funext ih)

/-- A substitution extended to contexts with one more variable. -/
def liftSubst (θ : (x : V) → Term L τ (σ x)) (s : L.Sorts) :
    (o : Option V) → Term L (snoc τ s) (snoc σ s o)
  | none => (Term.var none : Term L (snoc τ s) (snoc τ s none))
  | some x => (θ x).subst fun y => (Term.var (some y) : Term L (snoc τ s) (snoc τ s (some y)))

/-- Simultaneous substitution of terms for the free variables of a formula. -/
def Formula.subst : {V : Type} → {σ : V → L.Sorts} → Formula L σ → {W : Type} →
    {τ : W → L.Sorts} → ((x : V) → Term L τ (σ x)) → Formula L τ
  | _, _, .eq t u, _, _, θ => .eq (t.subst θ) (u.subst θ)
  | _, _, .rel p ts, _, _, θ => .rel p fun i => (ts i).subst θ
  | _, _, .top, _, _, _ => .top
  | _, _, .bot, _, _, _ => .bot
  | _, _, .and φ ψ, _, _, θ => .and (φ.subst θ) (ψ.subst θ)
  | _, _, .or φ ψ, _, _, θ => .or (φ.subst θ) (ψ.subst θ)
  | _, _, .ex s φ, _, _, θ => .ex s (φ.subst (liftSubst θ s))

theorem eval_liftSubst (M : Structure L) (θ : (x : V) → Term L τ (σ x)) (ρ : Val M τ)
    {s : L.Sorts} (a : M.carrier s) :
    (fun o => (liftSubst θ s o).eval M (snocVal M ρ a)) =
      snocVal M (fun x => (θ x).eval M ρ) a := by
  funext o
  cases o with
  | none => rfl
  | some x => exact Term.eval_subst M _ _ (θ x)

/-- Substitution lemma for formulas. -/
theorem Formula.realize_subst (M : Structure L) (φ : Formula L σ) :
    ∀ {W : Type} {τ : W → L.Sorts} (θ : (x : V) → Term L τ (σ x)) (ρ : Val M τ),
      (φ.subst θ).Realize M ρ ↔ φ.Realize M fun x => (θ x).eval M ρ := by
  induction φ with
  | eq t u =>
    intro W τ θ ρ
    simp only [Formula.subst, Formula.Realize, Term.eval_subst]
  | rel p ts =>
    intro W τ θ ρ
    simp only [Formula.subst, Formula.Realize, Term.eval_subst]
  | top => intro W τ θ ρ; exact Iff.rfl
  | bot => intro W τ θ ρ; exact Iff.rfl
  | and φ ψ ihφ ihψ =>
    intro W τ θ ρ
    exact and_congr (ihφ θ ρ) (ihψ θ ρ)
  | or φ ψ ihφ ihψ =>
    intro W τ θ ρ
    exact or_congr (ihφ θ ρ) (ihψ θ ρ)
  | ex s φ ih =>
    intro W τ θ ρ
    refine exists_congr fun a => ?_
    refine (ih (liftSubst θ s) (snocVal M ρ a)).trans ?_
    rw [eval_liftSubst]

end Subst

/-! ## Translations into defined terms -/

/-- A translation of signatures: a sort for every sort, a *term* for every operation and
a *formula* for every predicate, each in the context of the translated argument sorts. -/
structure Translation (L L' : Signature) where
  /-- The translation of sorts. -/
  sort : L.Sorts → L'.Sorts
  /-- The term that defines each operation. -/
  op : (f : L.Ops) → Term L' (fun i : L.arity f => sort (L.dom f i)) (sort (L.cod f))
  /-- The formula that defines each predicate. -/
  pred : (p : L.Preds) → Formula L' fun i : L.predArity p => sort (L.predDom p i)

namespace Translation

variable (ι : Translation L L')

/-- The reduct `ι* M` of an `L'`-structure along a translation. -/
def reduct (M : Structure L') : Structure L where
  carrier s := M.carrier (ι.sort s)
  fn f args := (ι.op f).eval M args
  rel p args := (ι.pred p).Realize M args

/-- The translation of a term. -/
def term {V : Type} {σ : V → L.Sorts} :
    {s : L.Sorts} → Term L σ s → Term L' (fun x => ι.sort (σ x)) (ι.sort s)
  | _, .var x => (Term.var x : Term L' (fun x => ι.sort (σ x)) (ι.sort (σ x)))
  | _, .app f ts => (ι.op f).subst fun i => term (ts i)

/-- Translated terms evaluate in `M` as the original terms do in the reduct. -/
theorem eval_term (M : Structure L') {V : Type} {σ : V → L.Sorts}
    (ρ : Val M fun x => ι.sort (σ x)) {s : L.Sorts} (t : Term L σ s) :
    (ι.term t).eval M ρ = t.eval (ι.reduct M) ρ := by
  induction t with
  | var x => rfl
  | app f ts ih =>
    refine (Term.eval_subst M _ ρ (ι.op f)).trans ?_
    exact congrArg (fun r : Val M fun i => ι.sort (L.dom f i) => (ι.op f).eval M r) (funext ih)

/-- The variables of an extended translated context, read in the translation of the
extended context. -/
def reidx {V : Type} (σ : V → L.Sorts) (s : L.Sorts) :
    (o : Option V) → Term L' (snoc (fun x => ι.sort (σ x)) (ι.sort s)) (ι.sort (snoc σ s o))
  | none => (Term.var none :
      Term L' (snoc (fun x => ι.sort (σ x)) (ι.sort s))
        (snoc (fun x => ι.sort (σ x)) (ι.sort s) none))
  | some x => (Term.var (some x) :
      Term L' (snoc (fun x => ι.sort (σ x)) (ι.sort s))
        (snoc (fun x => ι.sort (σ x)) (ι.sort s) (some x)))

/-- The translation of a formula. -/
def formula : {V : Type} → {σ : V → L.Sorts} → Formula L σ →
    Formula L' fun x => ι.sort (σ x)
  | _, _, .eq t u => .eq (ι.term t) (ι.term u)
  | _, _, .rel p ts => (ι.pred p).subst fun i => ι.term (ts i)
  | _, _, .top => .top
  | _, _, .bot => .bot
  | _, _, .and φ ψ => .and (formula φ) (formula ψ)
  | _, _, .or φ ψ => .or (formula φ) (formula ψ)
  | _, σ, .ex s φ => .ex (ι.sort s) ((formula φ).subst (ι.reidx σ s))

theorem eval_reidx (M : Structure L') {V : Type} {σ : V → L.Sorts}
    (ρ : Val M fun x => ι.sort (σ x)) {s : L.Sorts} (a : M.carrier (ι.sort s)) :
    (fun o => (ι.reidx σ s o).eval M (snocVal M ρ a)) =
      (snocVal (ι.reduct M) (σ := σ) (s := s) ρ a) := by
  funext o
  cases o <;> rfl

/-- A translated formula holds in `M` exactly when the formula holds in the reduct. -/
theorem realize_formula (M : Structure L') {V : Type} {σ : V → L.Sorts} (φ : Formula L σ) :
    ∀ ρ : Val M fun x => ι.sort (σ x),
      (ι.formula φ).Realize M ρ ↔ φ.Realize (ι.reduct M) ρ := by
  induction φ with
  | eq t u =>
    intro ρ
    show (ι.term t).eval M ρ = (ι.term u).eval M ρ ↔ _
    rw [eval_term, eval_term]
    exact Iff.rfl
  | rel p ts =>
    intro ρ
    refine (Formula.realize_subst M (ι.pred p) _ ρ).trans ?_
    simp only [eval_term]
    exact Iff.rfl
  | top => intro ρ; exact Iff.rfl
  | bot => intro ρ; exact Iff.rfl
  | and φ ψ ihφ ihψ => intro ρ; exact and_congr (ihφ ρ) (ihψ ρ)
  | or φ ψ ihφ ihψ => intro ρ; exact or_congr (ihφ ρ) (ihψ ρ)
  | ex s φ ih =>
    intro ρ
    refine exists_congr fun a => ?_
    refine (Formula.realize_subst M (ι.formula φ) _ (snocVal M ρ a)).trans ?_
    rw [eval_reidx]
    exact ih _

/-- The translation of a sequent. -/
def sequent (q : Sequent L) : Sequent L' where
  V := q.V
  ctx x := ι.sort (q.ctx x)
  hyp := ι.formula q.hyp
  concl := ι.formula q.concl

/-- The translation of a theory. -/
def theory (T : Theory L) : Theory L' :=
  ι.sequent '' T

/-- `lem:satisfaction` for many-sorted coherent sequents and translations into defined
terms: `M ⊨ ι(q) ↔ ι* M ⊨ q`. -/
theorem satisfaction (M : Structure L') (q : Sequent L) :
    (ι.sequent q).Satisfied M ↔ q.Satisfied (ι.reduct M) :=
  forall_congr' fun ρ => imp_congr (ι.realize_formula M q.hyp ρ) (ι.realize_formula M q.concl ρ)

/-- `lem:satisfaction` for theories: `M ⊨ ι(T) ↔ ι* M ⊨ T`. -/
theorem satisfaction_theory (M : Structure L') (T : Theory L) :
    Model M (ι.theory T) ↔ Model (ι.reduct M) T := by
  unfold Model theory
  rw [Set.forall_mem_image]
  exact forall₂_congr fun q _ => ι.satisfaction M q

/-- `cor:fiber`: `M` models `T' ∪ ι(T)` exactly when `M` models `T'` and its reduct
models `T`. -/
theorem fiber_model_iff (M : Structure L') (T' : Theory L') (T : Theory L) :
    Model M (T' ∪ ι.theory T) ↔ Model M T' ∧ Model (ι.reduct M) T := by
  rw [model_union_iff, satisfaction_theory]

end Translation

/-! ## Coequalizers and pushouts of presentations -/

/-- `M` satisfies the coequalizer sequent `⊤ ⊢ f = g` for two terms of one sort in one
context exactly when `f` and `g` evaluate equally under every valuation. -/
theorem satisfied_eq_iff (M : Structure L) {V : Type} {σ : V → L.Sorts} {s : L.Sorts}
    (f g : Term L σ s) :
    (⟨V, σ, .top, .eq f g⟩ : Sequent L).Satisfied M ↔ ∀ ρ : Val M σ, f.eval M ρ = g.eval M ρ := by
  unfold Sequent.Satisfied
  simp [Formula.Realize]

/-- `M` models `T` together with the coequalizer sequent `f = g` exactly when `M` models `T`
and `f`, `g` have the same interpretation in `M`: the set-model statement for a coequalizer
presentation, "imposing `f = g` keeps the models where `f = g`". -/
theorem model_insert_eq_iff (M : Structure L) (T : Theory L) {V : Type} {σ : V → L.Sorts}
    {s : L.Sorts} (f g : Term L σ s) :
    Model M (insert (⟨V, σ, .top, .eq f g⟩ : Sequent L) T) ↔
      Model M T ∧ ∀ ρ : Val M σ, f.eval M ρ = g.eval M ρ := by
  rw [model_insert_iff, satisfied_eq_iff]
  exact and_comm

/-- The model-theoretic half of a pushout of presentations: for translations of two
signatures into a common one, a structure for the common signature models the union of
the two translated theories exactly when both of its reducts model them.  Two applications
of `Translation.satisfaction_theory`; the common signature need not actually be the pushout
of the two translations' domains, so this is also the content of `fiber_model_iff` used
twice, once for each side. -/
theorem model_union_translated_iff {L₁ L₂ L : Signature} (ι₁ : Translation L₁ L)
    (ι₂ : Translation L₂ L) (M : Structure L) (T₁ : Theory L₁) (T₂ : Theory L₂) :
    Model M (ι₁.theory T₁ ∪ ι₂.theory T₂) ↔ Model (ι₁.reduct M) T₁ ∧ Model (ι₂.reduct M) T₂ := by
  rw [model_union_iff, ι₁.satisfaction_theory, ι₂.satisfaction_theory]

/-! ## Isomorphisms -/

/-- An isomorphism of structures: a bijection on every carrier that commutes with every
operation and preserves and reflects every predicate. -/
structure Iso (M N : Structure L) where
  /-- The bijection on each carrier. -/
  toEquiv : (s : L.Sorts) → M.carrier s ≃ N.carrier s
  /-- Operations commute with the bijections. -/
  map_fn : ∀ (f : L.Ops) (x : (i : L.arity f) → M.carrier (L.dom f i)),
    toEquiv _ (M.fn f x) = N.fn f fun i => toEquiv _ (x i)
  /-- Predicates are preserved and reflected. -/
  map_rel : ∀ (p : L.Preds) (x : (i : L.predArity p) → M.carrier (L.predDom p i)),
    M.rel p x ↔ N.rel p fun i => toEquiv _ (x i)

namespace Iso

variable {M N P : Structure L}

theorem ext {e e' : Iso M N} (h : ∀ s a, e.toEquiv s a = e'.toEquiv s a) : e = e' := by
  cases e with
  | mk t _ _ =>
    cases e' with
    | mk t' _ _ =>
      have : t = t' := funext fun s => Equiv.ext (h s)
      subst this
      rfl

/-- The identity isomorphism. -/
def refl (M : Structure L) : Iso M M where
  toEquiv _ := Equiv.refl _
  map_fn _ _ := rfl
  map_rel _ _ := Iff.rfl

/-- The inverse isomorphism. -/
def symm (e : Iso M N) : Iso N M where
  toEquiv s := (e.toEquiv s).symm
  map_fn f y := by
    apply (e.toEquiv _).injective
    rw [Equiv.apply_symm_apply, e.map_fn]
    exact congrArg (N.fn f) (funext fun i => (Equiv.apply_symm_apply _ _).symm)
  map_rel p y := by
    rw [e.map_rel]
    exact Iff.of_eq (congrArg (N.rel p) (funext fun i => (Equiv.apply_symm_apply _ _).symm))

/-- The composite isomorphism. -/
def trans (e : Iso M N) (e' : Iso N P) : Iso M P where
  toEquiv s := (e.toEquiv s).trans (e'.toEquiv s)
  map_fn f x := by
    show e'.toEquiv _ (e.toEquiv _ (M.fn f x)) = _
    rw [e.map_fn, e'.map_fn]
    rfl
  map_rel p x := (e.map_rel p x).trans (e'.map_rel p _)

variable (e : Iso M N)

/-- Isomorphisms commute with evaluation of terms. -/
theorem eval {V : Type} {σ : V → L.Sorts} (ρ : Val M σ) {s : L.Sorts} (t : Term L σ s) :
    e.toEquiv s (t.eval M ρ) = t.eval N fun x => e.toEquiv _ (ρ x) := by
  induction t with
  | var x => rfl
  | app f ts ih => exact (e.map_fn f _).trans (congrArg (N.fn f) (funext ih))

theorem snocVal {V : Type} {σ : V → L.Sorts} (ρ : Val M σ) {s : L.Sorts} (a : M.carrier s) :
    (fun o => e.toEquiv _ (ManySorted.snocVal M ρ a o)) =
      ManySorted.snocVal N (fun x => e.toEquiv _ (ρ x)) (e.toEquiv s a) := by
  funext o
  cases o <;> rfl

/-- Isomorphisms preserve and reflect truth of formulas. -/
theorem realize {V : Type} {σ : V → L.Sorts} (φ : Formula L σ) :
    ∀ ρ : Val M σ, φ.Realize M ρ ↔ φ.Realize N fun x => e.toEquiv _ (ρ x) := by
  induction φ with
  | eq t u =>
    intro ρ
    show t.eval M ρ = u.eval M ρ ↔ t.eval N _ = u.eval N _
    rw [← e.eval ρ t, ← e.eval ρ u]
    exact (e.toEquiv _).apply_eq_iff_eq.symm
  | rel p ts =>
    intro ρ
    refine (e.map_rel p _).trans ?_
    exact Iff.of_eq (congrArg (N.rel p) (funext fun i => e.eval ρ (ts i)))
  | top => intro ρ; exact Iff.rfl
  | bot => intro ρ; exact Iff.rfl
  | and φ ψ ihφ ihψ => intro ρ; exact and_congr (ihφ ρ) (ihψ ρ)
  | or φ ψ ihφ ihψ => intro ρ; exact or_congr (ihφ ρ) (ihψ ρ)
  | ex s φ ih =>
    intro ρ
    constructor
    · rintro ⟨a, ha⟩
      refine ⟨e.toEquiv s a, ?_⟩
      rw [← e.snocVal ρ a]
      exact (ih _).1 ha
    · rintro ⟨b, hb⟩
      refine ⟨(e.toEquiv s).symm b, (ih _).2 ?_⟩
      rw [e.snocVal ρ, Equiv.apply_symm_apply]
      exact hb

/-- Isomorphic structures satisfy the same sequents. -/
theorem satisfied_iff (e : Iso M N) (q : Sequent L) : q.Satisfied M ↔ q.Satisfied N := by
  constructor
  · intro h ρ' hh
    have hρ : (fun x => e.toEquiv _ ((e.toEquiv _).symm (ρ' x))) = ρ' :=
      funext fun x => Equiv.apply_symm_apply _ _
    rw [← hρ] at hh ⊢
    exact (e.realize _ _).1 (h _ ((e.realize _ _).2 hh))
  · intro h ρ hh
    exact (e.realize _ _).2 (h _ ((e.realize _ _).1 hh))

/-- Isomorphic structures model the same theories. -/
theorem model_iff (e : Iso M N) (T : Theory L) : Model M T ↔ Model N T :=
  forall₂_congr fun q _ => e.satisfied_iff q

end Iso

/-! ## Homomorphisms and the reduct as a functor -/

/-- A homomorphism of structures: a map on every carrier that commutes with every operation
and preserves every predicate. -/
structure Hom (M N : Structure L) where
  /-- The map on each carrier. -/
  toFun : (s : L.Sorts) → M.carrier s → N.carrier s
  /-- Operations commute with the maps. -/
  map_fn : ∀ (f : L.Ops) (x : (i : L.arity f) → M.carrier (L.dom f i)),
    toFun _ (M.fn f x) = N.fn f fun i => toFun _ (x i)
  /-- Predicates are preserved. -/
  map_rel : ∀ (p : L.Preds) (x : (i : L.predArity p) → M.carrier (L.predDom p i)),
    M.rel p x → N.rel p fun i => toFun _ (x i)

namespace Hom

variable {M N P : Structure L}

theorem ext {h h' : Hom M N} (e : ∀ s a, h.toFun s a = h'.toFun s a) : h = h' := by
  cases h with
  | mk t _ _ =>
    cases h' with
    | mk t' _ _ =>
      have : t = t' := funext fun s => funext (e s)
      subst this
      rfl

/-- The identity homomorphism. -/
def id (M : Structure L) : Hom M M where
  toFun _ a := a
  map_fn _ _ := rfl
  map_rel _ _ h := h

/-- The composite homomorphism, `g` after `h`. -/
def comp (g : Hom N P) (h : Hom M N) : Hom M P where
  toFun s a := g.toFun s (h.toFun s a)
  map_fn f x := (congrArg (g.toFun _) (h.map_fn f x)).trans (g.map_fn f _)
  map_rel p x hx := g.map_rel p _ (h.map_rel p x hx)

variable (h : Hom M N)

/-- Homomorphisms commute with evaluation of terms. -/
theorem eval {V : Type} {σ : V → L.Sorts} (ρ : Val M σ) {s : L.Sorts} (t : Term L σ s) :
    h.toFun s (t.eval M ρ) = t.eval N fun x => h.toFun _ (ρ x) := by
  induction t with
  | var x => rfl
  | app f ts ih => exact (h.map_fn f _).trans (congrArg (N.fn f) (funext ih))

theorem snocVal {V : Type} {σ : V → L.Sorts} (ρ : Val M σ) {s : L.Sorts} (a : M.carrier s) :
    (fun o => h.toFun _ (ManySorted.snocVal M ρ a o)) =
      ManySorted.snocVal N (fun x => h.toFun _ (ρ x)) (h.toFun s a) := by
  funext o
  cases o <;> rfl

/-- Homomorphisms preserve truth of coherent formulas. -/
theorem realize {V : Type} {σ : V → L.Sorts} (φ : Formula L σ) :
    ∀ ρ : Val M σ, φ.Realize M ρ → φ.Realize N fun x => h.toFun _ (ρ x) := by
  induction φ with
  | eq t u =>
    intro ρ hr
    show t.eval N _ = u.eval N _
    rw [← h.eval ρ t, ← h.eval ρ u]
    exact congrArg (h.toFun _) hr
  | rel p ts =>
    intro ρ hr
    exact (Iff.of_eq (congrArg (N.rel p) (funext fun i => h.eval ρ (ts i)))).1
      (h.map_rel p _ hr)
  | top => intro ρ hr; exact hr
  | bot => intro ρ hr; exact hr
  | and φ ψ ihφ ihψ => intro ρ hr; exact ⟨ihφ ρ hr.1, ihψ ρ hr.2⟩
  | or φ ψ ihφ ihψ => intro ρ hr; exact hr.imp (ihφ ρ) (ihψ ρ)
  | ex s φ ih =>
    rintro ρ ⟨a, ha⟩
    refine ⟨h.toFun s a, ?_⟩
    rw [← h.snocVal ρ a]
    exact ih _ ha

end Hom

/-- An isomorphism is a homomorphism. -/
def Iso.toHom {M N : Structure L} (e : Iso M N) : Hom M N where
  toFun s := e.toEquiv s
  map_fn := e.map_fn
  map_rel p x := (e.map_rel p x).1

namespace Translation

variable (ι : Translation L L') {M N P : Structure L'}

/-- The reduct of a homomorphism along a translation: the same maps, on the carriers of
the translated sorts.  It is a homomorphism because homomorphisms commute with defined
terms and preserve coherent formulas. -/
def reductHom (h : Hom M N) : Hom (ι.reduct M) (ι.reduct N) where
  toFun s := h.toFun (ι.sort s)
  map_fn f x := h.eval x (ι.op f)
  map_rel p x := h.realize (ι.pred p) x

/-- The reduct sends identities to identities. -/
theorem reductHom_id (M : Structure L') : ι.reductHom (Hom.id M) = Hom.id (ι.reduct M) :=
  Hom.ext fun _ _ => rfl

/-- The reduct sends composites to composites.  With `reductHom_id` this says that the
reduct along a translation is a functor from `L'`-structures to `L`-structures. -/
theorem reductHom_comp (g : Hom N P) (h : Hom M N) :
    ι.reductHom (g.comp h) = (ι.reductHom g).comp (ι.reductHom h) :=
  Hom.ext fun _ _ => rfl

end Translation

/-! ## Hard coding -/

/-- The four axiom families of the hard coding of `M`, for `N` with a constant `c s a` of
sort `s` for every element `a` of `M` of that sort: closure, distinctness, tables for
every operation symbol and rows for every predicate symbol.  Compare `eq:hardcode` in the
manuscript. -/
structure HardCoding (M N : Structure L) (c : (s : L.Sorts) → M.carrier s → N.carrier s) :
    Prop where
  /-- Closure: every element of `N` is named by a constant of its sort. -/
  closure : ∀ (s : L.Sorts) (y : N.carrier s), ∃ a, y = c s a
  /-- Distinctness: different elements of `M` have different constants. -/
  distinct : ∀ s : L.Sorts, Function.Injective (c s)
  /-- Tables for every operation symbol. -/
  tables : ∀ (f : L.Ops) (x : (i : L.arity f) → M.carrier (L.dom f i)),
    N.fn f (fun i => c _ (x i)) = c _ (M.fn f x)
  /-- Rows for every predicate symbol. -/
  preds : ∀ (p : L.Preds) (x : (i : L.predArity p) → M.carrier (L.predDom p i)),
    N.rel p (fun i => c _ (x i)) ↔ M.rel p x

namespace HardCoding

variable {M N N' : Structure L} {c : (s : L.Sorts) → M.carrier s → N.carrier s}

/-- Forward direction of `prop:hardcode`: the constants of a hard coding are the
components of an isomorphism. -/
noncomputable def toIso (h : HardCoding M N c) : Iso M N where
  toEquiv s := Equiv.ofBijective (c s)
    ⟨h.distinct s, fun y => (h.closure s y).imp fun _ ha => ha.symm⟩
  map_fn f x := (h.tables f x).symm
  map_rel p x := (h.preds p x).symm

theorem toIso_apply (h : HardCoding M N c) (s : L.Sorts) (a : M.carrier s) :
    h.toIso.toEquiv s a = c s a :=
  rfl

/-- Converse direction of `prop:hardcode`: the components of an isomorphism satisfy
closure, distinctness, tables and predicate rows. -/
theorem of_iso (e : Iso M N) : HardCoding M N fun s => e.toEquiv s where
  closure s y := ⟨(e.toEquiv s).symm y, (Equiv.apply_symm_apply _ _).symm⟩
  distinct s := (e.toEquiv s).injective
  tables f x := (e.map_fn f x).symm
  preds p x := (e.map_rel p x).symm

end HardCoding

/-- `prop:hardcode` for many-sorted signatures: `N` with constants `c` satisfies closure,
distinctness, tables and predicate rows exactly when `c` is an isomorphism from `M`. -/
theorem hardCoding_iff {M N : Structure L} {c : (s : L.Sorts) → M.carrier s → N.carrier s} :
    HardCoding M N c ↔ ∃ e : Iso M N, ∀ s a, e.toEquiv s a = c s a := by
  constructor
  · intro h
    exact ⟨h.toIso, h.toIso_apply⟩
  · rintro ⟨e, he⟩
    have : (fun s => (e.toEquiv s : M.carrier s → N.carrier s)) = c :=
      funext fun s => funext (he s)
    exact this ▸ HardCoding.of_iso e

/-- `cor:categorical` for many-sorted signatures: two hard codings of `M` are related by
exactly one isomorphism that sends each constant of the first to the same constant of the
second. -/
theorem hardCoding_categorical {M N N' : Structure L}
    {c : (s : L.Sorts) → M.carrier s → N.carrier s}
    {c' : (s : L.Sorts) → M.carrier s → N'.carrier s} (h : HardCoding M N c)
    (h' : HardCoding M N' c') :
    ∃! e : Iso N N', ∀ s a, e.toEquiv s (c s a) = c' s a := by
  refine ⟨h.toIso.symm.trans h'.toIso, fun s a => ?_, fun e he => Iso.ext fun s y => ?_⟩
  · show c' s ((h.toIso.toEquiv s).symm (c s a)) = c' s a
    rw [← h.toIso_apply s a, Equiv.symm_apply_apply]
  · obtain ⟨a, rfl⟩ := h.closure s y
    rw [he s a]
    show c' s a = c' s ((h.toIso.toEquiv s).symm (c s a))
    rw [← h.toIso_apply s a, Equiv.symm_apply_apply]

/-- `cor:unique` for many-sorted coherent theories: a hard coding of `M` models `T`
exactly when `M` does. -/
theorem model_iff_of_hardCoding {M N : Structure L}
    {c : (s : L.Sorts) → M.carrier s → N.carrier s} (h : HardCoding M N c) (T : Theory L) :
    Model N T ↔ Model M T :=
  (h.toIso.model_iff T).symm

/-- `cor:unique`: some hard coding of `M` models `T` exactly when `M` models `T`. -/
theorem exists_hardCoding_model_iff (M : Structure L) (T : Theory L) :
    (∃ (N : Structure L) (c : (s : L.Sorts) → M.carrier s → N.carrier s),
        HardCoding M N c ∧ Model N T) ↔ Model M T := by
  constructor
  · rintro ⟨N, c, h, hN⟩
    exact (model_iff_of_hardCoding h T).1 hN
  · intro hM
    exact ⟨M, _, HardCoding.of_iso (Iso.refl M), hM⟩

/-! ## The hard coding as a coherent theory -/

/-- The signature extended by a constant of sort `s` for every element of `C s`. -/
@[reducible] def Signature.withConstants (L : Signature) (C : L.Sorts → Type) : Signature where
  Sorts := L.Sorts
  Ops := L.Ops ⊕ (Σ s, C s)
  arity := Sum.elim L.arity fun _ => Empty
  dom o := match o with
    | .inl f => L.dom f
    | .inr _ => fun i => i.elim
  cod := Sum.elim L.cod Sigma.fst
  Preds := L.Preds
  predArity := L.predArity
  predDom := L.predDom

section Constants

variable {C : L.Sorts → Type}

/-- The reduct of a structure with constants to the original signature. -/
def Structure.base (N : Structure (L.withConstants C)) : Structure L where
  carrier := N.carrier
  fn f x := N.fn (.inl f) x
  rel p x := N.rel p x

/-- The value of the constant for `a` in a structure with constants. -/
def Structure.const (N : Structure (L.withConstants C)) (s : L.Sorts) (a : C s) : N.carrier s :=
  N.fn (.inr ⟨s, a⟩) fun i => i.elim

/-- The constant for `a`, as a term in any context. -/
def Term.const {V : Type} {σ : V → L.Sorts} {s : L.Sorts} (a : C s) :
    Term (L.withConstants C) σ s :=
  (Term.app (L := L.withConstants C) (Sum.inr ⟨s, a⟩) fun i => i.elim :
    Term (L.withConstants C) σ ((L.withConstants C).cod (.inr ⟨s, a⟩)))

theorem Term.eval_const (N : Structure (L.withConstants C)) {V : Type} {σ : V → L.Sorts}
    (ρ : Val N σ) {s : L.Sorts} (a : C s) :
    (Term.const a : Term (L.withConstants C) σ s).eval N ρ = N.const s a :=
  congrArg (N.fn (.inr ⟨s, a⟩)) (funext fun i => i.elim)

/-- An operation of the original signature applied to constants. -/
def Term.opConst {V : Type} {σ : V → L.Sorts} (f : L.Ops)
    (x : (i : L.arity f) → C (L.dom f i)) : Term (L.withConstants C) σ (L.cod f) :=
  (Term.app (L := L.withConstants C) (Sum.inl f) fun i =>
      (Term.const (x i) : Term (L.withConstants C) σ (L.dom f i)) :
    Term (L.withConstants C) σ ((L.withConstants C).cod (.inl f)))

theorem Term.eval_opConst (N : Structure (L.withConstants C)) {V : Type} {σ : V → L.Sorts}
    (ρ : Val N σ) (f : L.Ops) (x : (i : L.arity f) → C (L.dom f i)) :
    (Term.opConst f x : Term (L.withConstants C) σ (L.cod f)).eval N ρ =
      N.base.fn f fun i => N.const _ (x i) :=
  congrArg (N.fn (.inl f)) (funext fun i => Term.eval_const N ρ (x i))

/-- A predicate applied to constants. -/
def Formula.relConst {V : Type} {σ : V → L.Sorts} (p : L.Preds)
    (x : (i : L.predArity p) → C (L.predDom p i)) : Formula (L.withConstants C) σ :=
  .rel (L := L.withConstants C) p fun i =>
    (Term.const (x i) : Term (L.withConstants C) σ (L.predDom p i))

theorem Formula.realize_relConst (N : Structure (L.withConstants C)) {V : Type}
    {σ : V → L.Sorts} (ρ : Val N σ) (p : L.Preds)
    (x : (i : L.predArity p) → C (L.predDom p i)) :
    (Formula.relConst p x : Formula (L.withConstants C) σ).Realize N ρ ↔
      N.base.rel p fun i => N.const _ (x i) :=
  Iff.of_eq (congrArg (N.rel p) (funext fun i => Term.eval_const N ρ (x i)))

end Constants

/-- The disjunction of a finite list of formulas. -/
def Formula.disj {V : Type} {σ : V → L.Sorts} : List (Formula L σ) → Formula L σ
  | [] => .bot
  | φ :: l => .or φ (Formula.disj l)

theorem Formula.realize_disj (M : Structure L) {V : Type} {σ : V → L.Sorts} (ρ : Val M σ) :
    ∀ l : List (Formula L σ), (Formula.disj l).Realize M ρ ↔ ∃ φ ∈ l, φ.Realize M ρ
  | [] => by simp [Formula.disj, Formula.Realize]
  | φ :: l => by
    show φ.Realize M ρ ∨ (Formula.disj l).Realize M ρ ↔ _
    rw [Formula.realize_disj M ρ l]
    simp

section Theory

variable (M : Structure L)

/-- Closure: `⊤ ⊢_x ⋁_a x = c_a`, for a sort with finitely many elements. -/
noncomputable def closureSeq [∀ s, Fintype (M.carrier s)] (s : L.Sorts) :
    Sequent (L.withConstants M.carrier) where
  V := Unit
  ctx _ := s
  hyp := .top
  concl := Formula.disj ((Finset.univ : Finset (M.carrier s)).toList.map fun a =>
    .eq (Term.var () : Term (L.withConstants M.carrier) (fun _ : Unit => s) s) (Term.const a))

/-- Distinctness: `c_a = c_b ⊢ ⊥`. -/
def distinctSeq (s : L.Sorts) (a b : M.carrier s) : Sequent (L.withConstants M.carrier) where
  V := Empty
  ctx := Empty.elim
  hyp := .eq (s := s) (Term.const a) (Term.const b)
  concl := .bot

/-- A table row: `⊤ ⊢ f(c_x) = c_{f x}`. -/
def tableSeq (f : L.Ops) (x : (i : L.arity f) → M.carrier (L.dom f i)) :
    Sequent (L.withConstants M.carrier) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := .eq (s := L.cod f) (Term.opConst f x) (Term.const (M.fn f x))

/-- A positive predicate row: `⊤ ⊢ P(c_x)`. -/
def posSeq (p : L.Preds) (x : (i : L.predArity p) → M.carrier (L.predDom p i)) :
    Sequent (L.withConstants M.carrier) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := Formula.relConst p x

/-- A negative predicate row: `P(c_x) ⊢ ⊥`. -/
def negSeq (p : L.Preds) (x : (i : L.predArity p) → M.carrier (L.predDom p i)) :
    Sequent (L.withConstants M.carrier) where
  V := Empty
  ctx := Empty.elim
  hyp := Formula.relConst p x
  concl := .bot

/-- The hard-coding axioms of a structure with finite carriers, with table rows only for the
operations that satisfy `P`: closure, distinctness and predicate rows for everything, and no
sequent about the other operations. -/
noncomputable def hardCodingTheoryOn [∀ s, Fintype (M.carrier s)] (P : L.Ops → Prop) :
    Theory (L.withConstants M.carrier) :=
  {q | (∃ s, q = closureSeq M s) ∨ (∃ s a b, a ≠ b ∧ q = distinctSeq M s a b) ∨
    (∃ f x, P f ∧ q = tableSeq M f x) ∨ (∃ p x, M.rel p x ∧ q = posSeq M p x) ∨
    ∃ p x, ¬M.rel p x ∧ q = negSeq M p x}

/-- The hard coding `HC(M)` of a structure with finite carriers, as a coherent theory over
the signature with a constant for every element: the four families of `eq:hardcode`. -/
noncomputable def hardCodingTheory [∀ s, Fintype (M.carrier s)] :
    Theory (L.withConstants M.carrier) :=
  hardCodingTheoryOn M fun _ => True

variable {M} (N : Structure (L.withConstants M.carrier))

theorem satisfied_closureSeq [∀ s, Fintype (M.carrier s)] (s : L.Sorts) :
    (closureSeq M s).Satisfied N ↔ ∀ y : N.carrier s, ∃ a, y = N.const s a := by
  constructor
  · intro h y
    obtain ⟨φ, hφ, hr⟩ := (Formula.realize_disj N _ _).1 (h (fun _ => y) trivial)
    obtain ⟨a, -, rfl⟩ := List.mem_map.1 hφ
    exact ⟨a, Eq.trans hr (Term.eval_const N _ a)⟩
  · intro h ρ _
    obtain ⟨a, ha⟩ := h (ρ ())
    exact (Formula.realize_disj N _ _).2
      ⟨_, List.mem_map.2 ⟨a, Finset.mem_toList.2 (Finset.mem_univ a), rfl⟩,
        ha.trans (Term.eval_const N ρ a).symm⟩

theorem satisfied_distinctSeq (s : L.Sorts) (a b : M.carrier s) :
    (distinctSeq M s a b).Satisfied N ↔ N.const s a ≠ N.const s b := by
  constructor
  · intro h hab
    refine h (fun e => e.elim) ?_
    exact (Term.eval_const N _ a).trans (hab.trans (Term.eval_const N _ b).symm)
  · intro h ρ hr
    exact h ((Term.eval_const N ρ a).symm.trans (Eq.trans hr (Term.eval_const N ρ b)))

theorem satisfied_tableSeq (f : L.Ops) (x : (i : L.arity f) → M.carrier (L.dom f i)) :
    (tableSeq M f x).Satisfied N ↔
      N.base.fn f (fun i => N.const _ (x i)) = N.const _ (M.fn f x) := by
  constructor
  · intro h
    have := h (fun e => e.elim) trivial
    exact (Term.eval_opConst N _ f x).symm.trans (Eq.trans this (Term.eval_const N _ _))
  · intro h ρ _
    exact (Term.eval_opConst N ρ f x).trans (h.trans (Term.eval_const N ρ _).symm)

theorem satisfied_posSeq (p : L.Preds)
    (x : (i : L.predArity p) → M.carrier (L.predDom p i)) :
    (posSeq M p x).Satisfied N ↔ N.base.rel p fun i => N.const _ (x i) :=
  ⟨fun h => (Formula.realize_relConst N _ p x).1 (h (fun e => e.elim) trivial),
    fun h ρ _ => (Formula.realize_relConst N ρ p x).2 h⟩

theorem satisfied_negSeq (p : L.Preds)
    (x : (i : L.predArity p) → M.carrier (L.predDom p i)) :
    (negSeq M p x).Satisfied N ↔ ¬N.base.rel p fun i => N.const _ (x i) :=
  ⟨fun h hr => h (fun e => e.elim) ((Formula.realize_relConst N _ p x).2 hr),
    fun h ρ hr => h ((Formula.realize_relConst N ρ p x).1 hr)⟩

/-- The models of the hard-coding axioms with table rows for the operations satisfying `P`:
the constants exhaust every carrier, are distinct, commute with those operations and
preserve and reflect every predicate. -/
theorem model_hardCodingTheoryOn_iff [∀ s, Fintype (M.carrier s)] (P : L.Ops → Prop) :
    Model N (hardCodingTheoryOn M P) ↔
      (∀ (s : L.Sorts) (y : N.carrier s), ∃ a, y = N.const s a) ∧
      (∀ s : L.Sorts, Function.Injective (N.const s)) ∧
      (∀ f : L.Ops, P f → ∀ x : (i : L.arity f) → M.carrier (L.dom f i),
        N.base.fn f (fun i => N.const _ (x i)) = N.const _ (M.fn f x)) ∧
      ∀ (p : L.Preds) (x : (i : L.predArity p) → M.carrier (L.predDom p i)),
        N.base.rel p (fun i => N.const _ (x i)) ↔ M.rel p x := by
  constructor
  · intro h
    refine ⟨fun s => (satisfied_closureSeq N s).1 (h _ (Or.inl ⟨s, rfl⟩)), fun s a b hab => ?_,
      fun f hf x =>
        (satisfied_tableSeq N f x).1 (h _ (Or.inr (Or.inr (Or.inl ⟨f, x, hf, rfl⟩)))),
      fun p x => ⟨fun hr => ?_, fun hr => ?_⟩⟩
    · by_contra hne
      exact (satisfied_distinctSeq N s a b).1 (h _ (Or.inr (Or.inl ⟨s, a, b, hne, rfl⟩))) hab
    · by_contra hn
      exact (satisfied_negSeq N p x).1
        (h _ (Or.inr (Or.inr (Or.inr (Or.inr ⟨p, x, hn, rfl⟩))))) hr
    · exact (satisfied_posSeq N p x).1 (h _ (Or.inr (Or.inr (Or.inr (Or.inl ⟨p, x, hr, rfl⟩)))))
  · rintro ⟨hc, hd, ht, hp⟩ q
      (⟨s, rfl⟩ | ⟨s, a, b, hab, rfl⟩ | ⟨f, x, hf, rfl⟩ | ⟨p, x, hr, rfl⟩ | ⟨p, x, hr, rfl⟩)
    · exact (satisfied_closureSeq N s).2 (hc s)
    · exact (satisfied_distinctSeq N s a b).2 fun e => hab (hd s e)
    · exact (satisfied_tableSeq N f x).2 (ht f hf x)
    · exact (satisfied_posSeq N p x).2 ((hp p x).2 hr)
    · exact (satisfied_negSeq N p x).2 fun e => hr ((hp p x).1 e)

/-- `prop:hardcode` for the hard coding as a coherent theory: a structure for the signature
with constants is a model of `HC(M)` exactly when its constants are a hard coding of `M`
in its reduct, that is (`hardCoding_iff`) an isomorphism from `M` to the reduct. -/
theorem model_hardCodingTheory_iff [∀ s, Fintype (M.carrier s)] :
    Model N (hardCodingTheory M) ↔ HardCoding M N.base N.const :=
  (model_hardCodingTheoryOn_iff N _).trans
    ⟨fun ⟨hc, hd, ht, hp⟩ => ⟨hc, hd, fun f x => ht f trivial x, hp⟩,
      fun h => ⟨h.closure, h.distinct, fun f _ x => h.tables f x, h.preds⟩⟩

/-- `cor:categorical` for the hard coding as a coherent theory: the reducts of any two
models of `HC(M)` are related by exactly one isomorphism that preserves the constants. -/
theorem hardCodingTheory_categorical [∀ s, Fintype (M.carrier s)]
    (N' : Structure (L.withConstants M.carrier)) (h : Model N (hardCodingTheory M))
    (h' : Model N' (hardCodingTheory M)) :
    ∃! e : Iso N.base N'.base, ∀ s a, e.toEquiv s (N.const s a) = N'.const s a :=
  hardCoding_categorical ((model_hardCodingTheory_iff N).1 h)
    ((model_hardCodingTheory_iff N').1 h')

end Theory

/-! ## Structures whose constants denote themselves -/

section WithSelf

variable {C : L.Sorts → Type}

/-- `M` as a structure for the signature with a constant for each of its elements, every
constant denoting itself. -/
def Structure.withSelf (M : Structure L) : Structure (L.withConstants M.carrier) where
  carrier := M.carrier
  fn o := match o with
    | .inl f => M.fn f
    | .inr ⟨_, a⟩ => fun _ => a
  rel := M.rel

/-- An isomorphism of structures with constants preserves the constants. -/
theorem Iso.map_const {N N' : Structure (L.withConstants C)} (e : Iso N N') (s : L.Sorts)
    (a : C s) : e.toEquiv s (N.const s a) = N'.const s a :=
  (e.map_fn (.inr ⟨s, a⟩) _).trans (congrArg (N'.fn (.inr ⟨s, a⟩)) (funext fun i => i.elim))

/-- The reduct of an isomorphism of structures with constants. -/
def Iso.base {N N' : Structure (L.withConstants C)} (e : Iso N N') : Iso N.base N'.base where
  toEquiv := e.toEquiv
  map_fn f x := e.map_fn (.inl f) x
  map_rel p x := e.map_rel p x

/-- If the constants exhaust the carriers of `N`, there is at most one isomorphism out of
`N`. -/
theorem Iso.eq_of_closure {N N' : Structure (L.withConstants C)}
    (hc : ∀ (s : L.Sorts) (y : N.carrier s), ∃ a, y = N.const s a) (e e' : Iso N N') :
    e = e' :=
  Iso.ext fun s y => by
    obtain ⟨a, rfl⟩ := hc s y
    rw [e.map_const, e'.map_const]

variable {M : Structure L} {N N' : Structure (L.withConstants M.carrier)}

/-- A hard coding of `M`, as an isomorphism of structures with constants from `M` with its
constants denoting themselves. -/
noncomputable def HardCoding.toIsoWithSelf (h : HardCoding M N.base N.const) :
    Iso M.withSelf N where
  toEquiv := h.toIso.toEquiv
  map_fn o x := by
    cases o with
    | inl f => exact h.toIso.map_fn f x
    | inr c =>
      obtain ⟨s, a⟩ := c
      exact congrArg (N.fn (.inr ⟨s, a⟩)) (funext fun i => i.elim)
  map_rel p x := h.toIso.map_rel p x

/-- `prop:hardcode` over the signature with constants: the constants of `N` are a hard
coding of `M` exactly when `N` is isomorphic to `M` with its constants denoting themselves. -/
theorem iso_withSelf_iff : Nonempty (Iso M.withSelf N) ↔ HardCoding M N.base N.const := by
  constructor
  · rintro ⟨e⟩
    have hc : (fun s => (e.toEquiv s : M.carrier s → N.carrier s)) = N.const :=
      funext fun s => funext fun a => e.map_const s a
    rw [← hc]
    exact HardCoding.of_iso e.base
  · exact fun h => ⟨h.toIsoWithSelf⟩

/-- `cor:categorical` over the signature with constants: between two hard codings of `M`
there is exactly one isomorphism of structures with constants. -/
theorem HardCoding.existsUnique_iso (h : HardCoding M N.base N.const)
    (h' : HardCoding M N'.base N'.const) : ∃ e : Iso N N', ∀ e' : Iso N N', e' = e :=
  ⟨h.toIsoWithSelf.symm.trans h'.toIsoWithSelf, fun e' => Iso.eq_of_closure h.closure e' _⟩

/-- `cor:unique` for the hard coding as a coherent theory: a structure is a model of
`HC(M)` together with a theory `T` over the signature with constants exactly when its
constants are a hard coding of `M` and `M`, with its constants denoting themselves, is a
model of `T`. -/
theorem model_hardCodingTheory_union_iff [∀ s, Fintype (M.carrier s)]
    (T : Theory (L.withConstants M.carrier)) :
    Model N (hardCodingTheory M ∪ T) ↔ HardCoding M N.base N.const ∧ Model M.withSelf T := by
  rw [model_union_iff, model_hardCodingTheory_iff]
  exact and_congr_right fun h => (h.toIsoWithSelf.model_iff T).symm

/-- `cor:unique`, second statement, in general: any two models of `HC(M)` together with a
theory `T`, on any carriers, are related by exactly one isomorphism of structures with
constants. -/
theorem hardCodingTheory_union_categorical [∀ s, Fintype (M.carrier s)]
    (T : Theory (L.withConstants M.carrier)) (h : Model N (hardCodingTheory M ∪ T))
    (h' : Model N' (hardCodingTheory M ∪ T)) : ∃ e : Iso N N', ∀ e' : Iso N N', e' = e :=
  ((model_hardCodingTheory_union_iff T).1 h).1.existsUnique_iso
    ((model_hardCodingTheory_union_iff T).1 h').1

end WithSelf




/-! ## Pushouts of signature extensions and amalgamated structures -/

/-- Two structures on the same signature are equal when their carriers, operations and
predicates match (the latter two heterogeneously over the carrier equality). -/
theorem Structure.ext_heq {L : Signature} {M N : Structure L}
    (hc : M.carrier = N.carrier) (hf : HEq M.fn N.fn) (hr : HEq M.rel N.rel) : M = N := by
  cases M
  cases N
  simp only at hc
  subst hc
  cases hf
  cases hr
  rfl

private theorem structure_fn_heq {L : Signature} {A B : Structure L} (h : A = B) :
    HEq A.fn B.fn := by
  subst h
  exact HEq.rfl

private theorem structure_rel_heq {L : Signature} {A B : Structure L} (h : A = B) :
    HEq A.rel B.rel := by
  subst h
  exact HEq.rfl

private theorem heq_pi_fn {S Ops : Type} {arity : Ops → Type} {dom : (f : Ops) → arity f → S}
    {cod : Ops → S} {C₁ C₂ : S → Type} (hc : C₁ = C₂)
    {fn₁ : (f : Ops) → ((i : arity f) → C₁ (dom f i)) → C₁ (cod f)}
    {fn₂ : (f : Ops) → ((i : arity f) → C₂ (dom f i)) → C₂ (cod f)}
    (h : ∀ f, HEq (fn₁ f) (fn₂ f)) : HEq fn₁ fn₂ := by
  subst hc
  exact heq_of_eq (funext fun f => eq_of_heq (h f))

private theorem heq_pi_rel {S Preds : Type} {predArity : Preds → Type}
    {predDom : (p : Preds) → predArity p → S} {C₁ C₂ : S → Type} (hc : C₁ = C₂)
    {rel₁ : (p : Preds) → ((i : predArity p) → C₁ (predDom p i)) → Prop}
    {rel₂ : (p : Preds) → ((i : predArity p) → C₂ (predDom p i)) → Prop}
    (h : ∀ p, HEq (rel₁ p) (rel₂ p)) : HEq rel₁ rel₂ := by
  subst hc
  exact heq_of_eq (funext fun p => eq_of_heq (h p))

private theorem heq_app_fn {S Ops : Type} {arity : Ops → Type} {dom : (f : Ops) → arity f → S}
    {cod : Ops → S} {C₁ C₂ : S → Type} (hc : C₁ = C₂)
    {fn₁ : (f : Ops) → ((i : arity f) → C₁ (dom f i)) → C₁ (cod f)}
    {fn₂ : (f : Ops) → ((i : arity f) → C₂ (dom f i)) → C₂ (cod f)}
    (h : HEq fn₁ fn₂) (f : Ops) : HEq (fn₁ f) (fn₂ f) := by
  subst hc
  exact heq_of_eq (congrFun (eq_of_heq h) f)

private theorem heq_app_rel {S Preds : Type} {predArity : Preds → Type}
    {predDom : (p : Preds) → predArity p → S} {C₁ C₂ : S → Type} (hc : C₁ = C₂)
    {rel₁ : (p : Preds) → ((i : predArity p) → C₁ (predDom p i)) → Prop}
    {rel₂ : (p : Preds) → ((i : predArity p) → C₂ (predDom p i)) → Prop}
    (h : HEq rel₁ rel₂) (p : Preds) : HEq (rel₁ p) (rel₂ p) := by
  subst hc
  exact heq_of_eq (congrFun (eq_of_heq h) p)

private theorem heq_cast_fn {S ι : Type} {C₁ C₂ : S → Type} (hc : C₁ = C₂)
    (c : ∀ s, C₁ s = C₂ s) (d : ι → S) (r : S)
    (f : ((i : ι) → C₂ (d i)) → C₂ r) :
    HEq (fun x : (i : ι) → C₁ (d i) =>
      cast (c r).symm (f fun i => cast (c (d i)) (x i))) f := by
  subst hc
  have hcr : c = fun _ => rfl := funext fun _ => rfl
  subst hcr
  rfl

private theorem heq_cast_rel {S ι : Type} {C₁ C₂ : S → Type} (hc : C₁ = C₂)
    (c : ∀ s, C₁ s = C₂ s) (d : ι → S)
    (r : ((i : ι) → C₂ (d i)) → Prop) :
    HEq (fun x : (i : ι) → C₁ (d i) => r fun i => cast (c (d i)) (x i)) r := by
  subst hc
  have hcr : c = fun _ => rfl := funext fun _ => rfl
  subst hcr
  rfl

/-- An extension of a signature `L₀` by new sorts, new operation symbols and new
predicate symbols whose argument and result sorts may come from `L₀` or the new sorts. -/
structure SigExtension (L₀ : Signature) where
  /-- New sorts added to `L₀`. -/
  Sorts : Type
  /-- New operation symbols added to `L₀`. -/
  Ops : Type
  /-- Argument positions of each new operation symbol. -/
  arity : Ops → Type
  /-- Sort of each argument of a new operation symbol. -/
  dom : (f : Ops) → arity f → L₀.Sorts ⊕ Sorts
  /-- Result sort of each new operation symbol. -/
  cod : Ops → L₀.Sorts ⊕ Sorts
  /-- New predicate symbols added to `L₀`. -/
  Preds : Type
  /-- Argument positions of each new predicate symbol. -/
  predArity : Preds → Type
  /-- Sort of each argument of a new predicate symbol. -/
  predDom : (p : Preds) → predArity p → L₀.Sorts ⊕ Sorts

/-- Extend a signature `L₀` by `E`: the disjoint union of the base and new symbols. -/
@[reducible] def Signature.extend (L₀ : Signature) (E : SigExtension L₀) : Signature where
  Sorts := L₀.Sorts ⊕ E.Sorts
  Ops := L₀.Ops ⊕ E.Ops
  arity := Sum.elim L₀.arity E.arity
  dom o := match o with
    | .inl f => fun i => .inl (L₀.dom f i)
    | .inr f => E.dom f
  cod := Sum.elim (fun f => .inl (L₀.cod f)) E.cod
  Preds := L₀.Preds ⊕ E.Preds
  predArity := Sum.elim L₀.predArity E.predArity
  predDom p := match p with
    | .inl q => fun i => .inl (L₀.predDom q i)
    | .inr q => E.predDom q

namespace SigExtension

variable {L₀ : Signature}

/-- The pushout extension of `E₁` and `E₂` over `L₀`: the disjoint union of their new
sorts, operations and predicates. -/
@[reducible] def sum (E₁ E₂ : SigExtension L₀) : SigExtension L₀ where
  Sorts := E₁.Sorts ⊕ E₂.Sorts
  Ops := E₁.Ops ⊕ E₂.Ops
  arity := Sum.elim E₁.arity E₂.arity
  dom o := match o with
    | .inl f => fun i => Sum.map id Sum.inl (E₁.dom f i)
    | .inr f => fun i => Sum.map id Sum.inr (E₂.dom f i)
  cod := Sum.elim (fun f => Sum.map id Sum.inl (E₁.cod f))
    (fun f => Sum.map id Sum.inr (E₂.cod f))
  Preds := E₁.Preds ⊕ E₂.Preds
  predArity := Sum.elim E₁.predArity E₂.predArity
  predDom p := match p with
    | .inl q => fun i => Sum.map id Sum.inl (E₁.predDom q i)
    | .inr q => fun i => Sum.map id Sum.inr (E₂.predDom q i)

/-- The pushout signature of `L₀.extend E₁` and `L₀.extend E₂` along `L₀`. -/
@[reducible] def pushout (E₁ E₂ : SigExtension L₀) : Signature :=
  L₀.extend (E₁.sum E₂)

/-- The inclusion of `L₀` into `L₀.extend E`. -/
@[reducible] def incl (E : SigExtension L₀) : Translation L₀ (L₀.extend E) where
  sort := Sum.inl
  op f := Term.app (L := L₀.extend E) (Sum.inl f) fun i => Term.var i
  pred p := Formula.rel (L := L₀.extend E) (Sum.inl p) fun i => Term.var i

/-- The left leg `L₀.extend E₁ → E₁.pushout E₂` of the pushout. -/
@[reducible] def inl (E₁ E₂ : SigExtension L₀) :
    Translation (L₀.extend E₁) (E₁.pushout E₂) where
  sort := Sum.map id Sum.inl
  op f := match f with
    | .inl f₀ => Term.app (L := E₁.pushout E₂) (Sum.inl f₀) fun i => Term.var i
    | .inr f₁ => Term.app (L := E₁.pushout E₂) (Sum.inr (Sum.inl f₁)) fun i => Term.var i
  pred p := match p with
    | .inl p₀ => Formula.rel (L := E₁.pushout E₂) (Sum.inl p₀) fun i => Term.var i
    | .inr p₁ => Formula.rel (L := E₁.pushout E₂) (Sum.inr (Sum.inl p₁)) fun i => Term.var i

/-- The right leg `L₀.extend E₂ → E₁.pushout E₂` of the pushout. -/
@[reducible] def inr (E₁ E₂ : SigExtension L₀) :
    Translation (L₀.extend E₂) (E₁.pushout E₂) where
  sort := Sum.map id Sum.inr
  op f := match f with
    | .inl f₀ => Term.app (L := E₁.pushout E₂) (Sum.inl f₀) fun i => Term.var i
    | .inr f₂ => Term.app (L := E₁.pushout E₂) (Sum.inr (Sum.inr f₂)) fun i => Term.var i
  pred p := match p with
    | .inl p₀ => Formula.rel (L := E₁.pushout E₂) (Sum.inl p₀) fun i => Term.var i
    | .inr p₂ => Formula.rel (L := E₁.pushout E₂) (Sum.inr (Sum.inr p₂)) fun i => Term.var i

/-- Pairs of structures for `L₀.extend E₁` and `L₀.extend E₂` with equal reducts to `L₀`. -/
abbrev Amalgam (E₁ E₂ : SigExtension L₀) : Type 1 :=
  { p : Structure (L₀.extend E₁) × Structure (L₀.extend E₂) //
    E₁.incl.reduct p.1 = E₂.incl.reduct p.2 }

/-- The carriers of the amalgamated structure for `E₁.pushout E₂`. -/
def amalgCarrier {E₁ E₂ : SigExtension L₀}
    (M₁ : Structure (L₀.extend E₁)) (M₂ : Structure (L₀.extend E₂)) :
    (E₁.pushout E₂).Sorts → Type
  | .inl s₀ => M₁.carrier (.inl s₀)
  | .inr (.inl s₁) => M₁.carrier (.inr s₁)
  | .inr (.inr s₂) => M₂.carrier (.inr s₂)

theorem amalgCarrier_inl {E₁ E₂ : SigExtension L₀}
    (M₁ : Structure (L₀.extend E₁)) (M₂ : Structure (L₀.extend E₂))
    (s : L₀.Sorts ⊕ E₁.Sorts) :
    amalgCarrier M₁ M₂ (Sum.map id Sum.inl s) = M₁.carrier s := by
  cases s <;> rfl

theorem amalgCarrier_inr {E₁ E₂ : SigExtension L₀}
    {M₁ : Structure (L₀.extend E₁)} {M₂ : Structure (L₀.extend E₂)}
    (h : E₁.incl.reduct M₁ = E₂.incl.reduct M₂) (s : L₀.Sorts ⊕ E₂.Sorts) :
    amalgCarrier M₁ M₂ (Sum.map id Sum.inr s) = M₂.carrier s := by
  cases s with
  | inl s₀ => exact congrFun (congrArg Structure.carrier h) s₀
  | inr s₂ => rfl

/-- The amalgamated `E₁.pushout E₂`-structure built from a compatible pair. -/
def amalg {E₁ E₂ : SigExtension L₀} {M₁ : Structure (L₀.extend E₁)}
    {M₂ : Structure (L₀.extend E₂)} (h : E₁.incl.reduct M₁ = E₂.incl.reduct M₂) :
    Structure (E₁.pushout E₂) where
  carrier := amalgCarrier M₁ M₂
  fn o x := match o with
    | .inl f₀ => M₁.fn (.inl f₀) x
    | .inr (.inl f₁) => cast (amalgCarrier_inl M₁ M₂ (E₁.cod f₁)).symm
        (M₁.fn (.inr f₁) fun i => cast (amalgCarrier_inl M₁ M₂ (E₁.dom f₁ i)) (x i))
    | .inr (.inr f₂) => cast (amalgCarrier_inr h (E₂.cod f₂)).symm
        (M₂.fn (.inr f₂) fun i => cast (amalgCarrier_inr h (E₂.dom f₂ i)) (x i))
  rel p x := match p with
    | .inl p₀ => M₁.rel (.inl p₀) x
    | .inr (.inl p₁) =>
        M₁.rel (.inr p₁) fun i => cast (amalgCarrier_inl M₁ M₂ (E₁.predDom p₁ i)) (x i)
    | .inr (.inr p₂) =>
        M₂.rel (.inr p₂) fun i => cast (amalgCarrier_inr h (E₂.predDom p₂ i)) (x i)

theorem inl_reduct_amalg {E₁ E₂ : SigExtension L₀} {M₁ : Structure (L₀.extend E₁)}
    {M₂ : Structure (L₀.extend E₂)} (h : E₁.incl.reduct M₁ = E₂.incl.reduct M₂) :
    (E₁.inl E₂).reduct (amalg h) = M₁ := by
  have hc : ((E₁.inl E₂).reduct (amalg h)).carrier = M₁.carrier :=
    funext (amalgCarrier_inl M₁ M₂)
  refine Structure.ext_heq hc (heq_pi_fn hc fun o => ?_) (heq_pi_rel hc fun p => ?_)
  · cases o with
    | inl f₀ => exact HEq.rfl
    | inr f₁ => exact heq_cast_fn hc (amalgCarrier_inl M₁ M₂) (E₁.dom f₁) (E₁.cod f₁) (M₁.fn (.inr f₁))
  · cases p with
    | inl p₀ => exact HEq.rfl
    | inr p₁ => exact heq_cast_rel hc (amalgCarrier_inl M₁ M₂) (E₁.predDom p₁) (M₁.rel (.inr p₁))

theorem inr_reduct_amalg {E₁ E₂ : SigExtension L₀} {M₁ : Structure (L₀.extend E₁)}
    {M₂ : Structure (L₀.extend E₂)} (h : E₁.incl.reduct M₁ = E₂.incl.reduct M₂) :
    (E₁.inr E₂).reduct (amalg h) = M₂ := by
  have hc : ((E₁.inr E₂).reduct (amalg h)).carrier = M₂.carrier :=
    funext (amalgCarrier_inr h)
  have hc₀ : (E₁.incl.reduct M₁).carrier = (E₂.incl.reduct M₂).carrier :=
    congrArg Structure.carrier h
  refine Structure.ext_heq hc (heq_pi_fn hc fun o => ?_) (heq_pi_rel hc fun p => ?_)
  · cases o with
    | inl f₀ => exact heq_app_fn hc₀ (structure_fn_heq h) f₀
    | inr f₂ => exact heq_cast_fn hc (amalgCarrier_inr h) (E₂.dom f₂) (E₂.cod f₂) (M₂.fn (.inr f₂))
  · cases p with
    | inl p₀ => exact heq_app_rel hc₀ (structure_rel_heq h) p₀
    | inr p₂ => exact heq_cast_rel hc (amalgCarrier_inr h) (E₂.predDom p₂) (M₂.rel (.inr p₂))

theorem pushout_reducts_agree {E₁ E₂ : SigExtension L₀} (M : Structure (E₁.pushout E₂)) :
    E₁.incl.reduct ((E₁.inl E₂).reduct M) = E₂.incl.reduct ((E₁.inr E₂).reduct M) :=
  rfl

theorem amalg_reduct {E₁ E₂ : SigExtension L₀} (M : Structure (E₁.pushout E₂)) :
    amalg (pushout_reducts_agree M) = M := by
  have hc : (amalg (pushout_reducts_agree M)).carrier = M.carrier := by
    funext s
    rcases s with s₀ | s₁ | s₂ <;> rfl
  have hcL : (fun s => amalgCarrier ((E₁.inl E₂).reduct M) ((E₁.inr E₂).reduct M)
      (Sum.map id Sum.inl s)) = fun s => M.carrier (Sum.map id Sum.inl s) :=
    funext (amalgCarrier_inl ((E₁.inl E₂).reduct M) ((E₁.inr E₂).reduct M))
  have hcR : (fun s => amalgCarrier ((E₁.inl E₂).reduct M) ((E₁.inr E₂).reduct M)
      (Sum.map id Sum.inr s)) = fun s => M.carrier (Sum.map id Sum.inr s) :=
    funext (amalgCarrier_inr (pushout_reducts_agree M))
  refine Structure.ext_heq hc (heq_pi_fn hc fun o => ?_) (heq_pi_rel hc fun p => ?_)
  · rcases o with f₀ | f₁ | f₂
    · exact HEq.rfl
    · exact heq_cast_fn hcL (amalgCarrier_inl ((E₁.inl E₂).reduct M) ((E₁.inr E₂).reduct M))
        (E₁.dom f₁) (E₁.cod f₁) (((E₁.inl E₂).reduct M).fn (.inr f₁))
    · exact heq_cast_fn hcR (amalgCarrier_inr (pushout_reducts_agree M))
        (E₂.dom f₂) (E₂.cod f₂) (((E₁.inr E₂).reduct M).fn (.inr f₂))
  · rcases p with p₀ | p₁ | p₂
    · exact HEq.rfl
    · exact heq_cast_rel hcL (amalgCarrier_inl ((E₁.inl E₂).reduct M) ((E₁.inr E₂).reduct M))
        (E₁.predDom p₁) (((E₁.inl E₂).reduct M).rel (.inr p₁))
    · exact heq_cast_rel hcR (amalgCarrier_inr (pushout_reducts_agree M))
        (E₂.predDom p₂) (((E₁.inr E₂).reduct M).rel (.inr p₂))

/-- Structures for the pushout signature `E₁.pushout E₂` correspond bijectively to
amalgams: pairs of structures for `L₀.extend E₁` and `L₀.extend E₂` with equal reducts
to `L₀`. -/
def structurePushoutEquiv (E₁ E₂ : SigExtension L₀) :
    Structure (E₁.pushout E₂) ≃ Amalgam E₁ E₂ where
  toFun M := ⟨((E₁.inl E₂).reduct M, (E₁.inr E₂).reduct M), pushout_reducts_agree M⟩
  invFun p := amalg p.2
  left_inv M := amalg_reduct M
  right_inv p := by
    rcases p with ⟨⟨M₁, M₂⟩, h⟩
    exact Subtype.ext (Prod.ext (inl_reduct_amalg h) (inr_reduct_amalg h))

/-- A structure for the pushout signature models the union of the two translated theories
exactly when its left and right reducts model them. -/
theorem model_pushout_iff (E₁ E₂ : SigExtension L₀) (M : Structure (E₁.pushout E₂))
    (T₁ : Theory (L₀.extend E₁)) (T₂ : Theory (L₀.extend E₂)) :
    Model M ((E₁.inl E₂).theory T₁ ∪ (E₁.inr E₂).theory T₂) ↔
      Model ((E₁.inl E₂).reduct M) T₁ ∧ Model ((E₁.inr E₂).reduct M) T₂ :=
  model_union_translated_iff (E₁.inl E₂) (E₁.inr E₂) M T₁ T₂

/-- Set-models of a pushout presentation correspond bijectively to amalgams of set-models
of the two presentations with equal reducts to the shared signature. -/
def modelPushoutEquiv (E₁ E₂ : SigExtension L₀)
    (T₁ : Theory (L₀.extend E₁)) (T₂ : Theory (L₀.extend E₂)) :
    { M : Structure (E₁.pushout E₂) //
      Model M ((E₁.inl E₂).theory T₁ ∪ (E₁.inr E₂).theory T₂) } ≃
      { p : { M₁ : Structure (L₀.extend E₁) // Model M₁ T₁ } ×
            { M₂ : Structure (L₀.extend E₂) // Model M₂ T₂ } //
        E₁.incl.reduct p.1.1 = E₂.incl.reduct p.2.1 } where
  toFun M :=
    ⟨(⟨(E₁.inl E₂).reduct M.1, ((model_pushout_iff E₁ E₂ M.1 T₁ T₂).1 M.2).1⟩,
      ⟨(E₁.inr E₂).reduct M.1, ((model_pushout_iff E₁ E₂ M.1 T₁ T₂).1 M.2).2⟩),
      pushout_reducts_agree M.1⟩
  invFun p :=
    ⟨amalg p.2, (model_pushout_iff E₁ E₂ (amalg p.2) T₁ T₂).2
      ⟨(inl_reduct_amalg p.2).symm ▸ p.1.1.2, (inr_reduct_amalg p.2).symm ▸ p.1.2.2⟩⟩
  left_inv M := Subtype.ext (amalg_reduct M.1)
  right_inv p := by
    rcases p with ⟨⟨⟨M₁, h₁⟩, ⟨M₂, h₂⟩⟩, h⟩
    exact Subtype.ext (Prod.ext (Subtype.ext (inl_reduct_amalg h))
      (Subtype.ext (inr_reduct_amalg h)))

/-- Pairs of homomorphisms on the left and right reducts whose reducts to `L₀` agree. -/
abbrev AmalgamHom {E₁ E₂ : SigExtension L₀} (M N : Structure (E₁.pushout E₂)) : Type :=
  { p : Hom ((E₁.inl E₂).reduct M) ((E₁.inl E₂).reduct N) ×
        Hom ((E₁.inr E₂).reduct M) ((E₁.inr E₂).reduct N) //
    E₁.incl.reductHom p.1 = E₂.incl.reductHom p.2 }

def amalgamHomFun {E₁ E₂ : SigExtension L₀} {M N : Structure (E₁.pushout E₂)}
    (p : AmalgamHom M N) (s : (E₁.pushout E₂).Sorts) (a : M.carrier s) : N.carrier s :=
  match s with
  | .inl s₀ => p.1.1.toFun (.inl s₀) a
  | .inr (.inl s₁) => p.1.1.toFun (.inr s₁) a
  | .inr (.inr s₂) => p.1.2.toFun (.inr s₂) a

theorem amalgamHom_inl_eq {E₁ E₂ : SigExtension L₀} {M N : Structure (E₁.pushout E₂)}
    (p : AmalgamHom M N) (s₀ : L₀.Sorts) (a : M.carrier (.inl s₀)) :
    p.1.1.toFun (.inl s₀) a = p.1.2.toFun (.inl s₀) a :=
  congrFun (congrFun (congrArg Hom.toFun p.2) s₀) a

theorem amalgamHomFun_inl {E₁ E₂ : SigExtension L₀} {M N : Structure (E₁.pushout E₂)}
    (p : AmalgamHom M N) (s : L₀.Sorts ⊕ E₁.Sorts) (a : M.carrier (Sum.map id Sum.inl s)) :
    amalgamHomFun p (Sum.map id Sum.inl s) a = p.1.1.toFun s a := by
  cases s <;> rfl

theorem amalgamHomFun_inr {E₁ E₂ : SigExtension L₀} {M N : Structure (E₁.pushout E₂)}
    (p : AmalgamHom M N) (s : L₀.Sorts ⊕ E₂.Sorts) (a : M.carrier (Sum.map id Sum.inr s)) :
    amalgamHomFun p (Sum.map id Sum.inr s) a = p.1.2.toFun s a := by
  cases s with
  | inl s₀ => exact amalgamHom_inl_eq p s₀ a
  | inr s₂ => rfl

/-- Homomorphisms between pushout structures correspond bijectively to pairs of
homomorphisms on their left and right reducts agreeing on the shared reduct. -/
def homPushoutEquiv {E₁ E₂ : SigExtension L₀} (M N : Structure (E₁.pushout E₂)) :
    Hom M N ≃ AmalgamHom M N where
  toFun h := ⟨((E₁.inl E₂).reductHom h, (E₁.inr E₂).reductHom h), Hom.ext fun _ _ => rfl⟩
  invFun p :=
    { toFun := amalgamHomFun p
      map_fn := fun o x => by
        rcases o with f₀ | f₁ | f₂
        · exact p.1.1.map_fn (.inl f₀) x
        · exact (amalgamHomFun_inl p _ _).trans
            ((p.1.1.map_fn (.inr f₁) x).trans
              (congrArg (N.fn (.inr (.inl f₁))) (funext fun i => (amalgamHomFun_inl p _ _).symm)))
        · exact (amalgamHomFun_inr p _ _).trans
            ((p.1.2.map_fn (.inr f₂) x).trans
              (congrArg (N.fn (.inr (.inr f₂))) (funext fun i => (amalgamHomFun_inr p _ _).symm)))
      map_rel := fun q x hq => by
        rcases q with p₀ | p₁ | p₂
        · exact p.1.1.map_rel (.inl p₀) x hq
        · have h := p.1.1.map_rel (.inr p₁) x hq
          refine (Iff.of_eq (congrArg (N.rel (.inr (.inl p₁))) (funext fun i => ?_))).1 h
          exact (amalgamHomFun_inl p _ _).symm
        · have h := p.1.2.map_rel (.inr p₂) x hq
          refine (Iff.of_eq (congrArg (N.rel (.inr (.inr p₂))) (funext fun i => ?_))).1 h
          exact (amalgamHomFun_inr p _ _).symm }
  left_inv h := Hom.ext fun s a => by
    rcases s with s₀ | s₁ | s₂ <;> rfl
  right_inv p := by
    rcases p with ⟨⟨h₁, h₂⟩, hp⟩
    refine Subtype.ext (Prod.ext (Hom.ext fun s a => ?_) (Hom.ext fun s a => ?_))
    · exact amalgamHomFun_inl ⟨(h₁, h₂), hp⟩ s a
    · exact amalgamHomFun_inr ⟨(h₁, h₂), hp⟩ s a

end SigExtension

/-! ## Homomorphisms of coequalizer models -/

/-- A homomorphism of structures between models of `T ∪ {f = g}` is identically a
homomorphism of them as models of the base theory `T`: imposing `f = g` restricts the
objects (models) without changing hom-sets (full subcategory inclusion). -/
def coequalizerHomEquiv (T : Theory L) {V : Type} {σ : V → L.Sorts} {s : L.Sorts}
    (f g : Term L σ s)
    (M N : { M : Structure L // Model M (insert (⟨V, σ, .top, .eq f g⟩ : Sequent L) T) }) :
    Hom M.1 N.1 ≃
      Hom (⟨M.1, ((model_insert_eq_iff M.1 T f g).1 M.2).1⟩ : { M : Structure L // Model M T }).1
          (⟨N.1, ((model_insert_eq_iff N.1 T f g).1 N.2).1⟩ : { M : Structure L // Model M T }).1 :=
  Equiv.refl (Hom M.1 N.1)

end CategoricalGnn.ManySorted
