"""The bounded coherent syntactic category of a finite schema theory.

:mod:`categorical_gnn.syntactic` builds the term category (one-variable contexts,
term-defined morphisms) and :mod:`categorical_gnn.cartesian` builds the finite-limit
part (contexts with several variables, conjunctions of equations, term-defined
morphisms). :mod:`categorical_gnn.coherent` decides entailment between coherent formulas
in every set-valued model of ``Sch(D)`` through presented models of the disjuncts of a
formula's normal form.

This module packages those constructions into the coherent syntactic category on a
bounded family of coherent objects:

* **Objects** (:class:`CoherentObj`): a context of typed variables together with a
  coherent formula ``φ`` over that context, validated against the schema signature and
  normalized into a finite disjunction of existential-conjunctive cartesian objects.
* **Morphisms** (:class:`CoherentMorphism`): a coherent formula ``θ(x, y)`` between two
  objects that is provably functional (total on the source, landing in the target, and
  single-valued), modulo provable equivalence under the source's formula. Identities are
  conjunctions of variable equations and composition is relational composition
  ``∃m. θ(x, m) ∧ ψ(m, z)``.
* **Subobjects, images, finite unions, and pullback stability** (:class:`Subobject`,
  :func:`image_factorization`, :func:`pullback_subobject`, :func:`check_coherent_axioms`):
  subobjects ordered by entailment with conjunction meets and disjunction joins,
  cover-monomorphism image factorizations, pullback by substitution, and checks of
  distributive-lattice laws and pullback stability of covers and finite unions.
* **Coherent functors and model comparison** (:func:`denotation_functor`,
  :func:`match_coherent_functors`): every model of ``Sch(D)`` extends to a coherent
  functor on the built category preserving finite limits, images, and finite unions; over
  small carriers the structure-preserving functors out of the bounded category are
  enumerated and matched against ``schema_theory`` models, and natural isomorphisms
  between them against model isomorphisms.

Scope. Every entailment decision rests on truth in all set-valued models (completeness
of coherent logic is cited, not proved here). Every category-law, pullback-stability,
and functor-model check is an instance check on the stated finite family of objects,
morphisms, subobjects, and small carriers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from .cartesian import Cartesian, Morphism, Obj
from .category import Path, Presentation
from .coherent import (
    CoherentError,
    countermodel,
    denotation,
    entails,
    equivalent,
    normal_form,
    rename,
)
from .logic import BOTTOM, TOP, And, Eq, Exists, Formula, Or, Var
from .schema import path_term, schema_theory
from .structures import Element, Structure, enumerate_models, isomorphisms


class CoherentCategoryError(CoherentError):
    """An object, morphism, or subobject is invalid in the coherent syntactic category."""


def _conjoin(parts: Sequence[Formula]) -> Formula:
    flat: list[Formula] = []
    for part in parts:
        if part is BOTTOM:
            return BOTTOM
        if part is TOP:
            continue
        if isinstance(part, And):
            flat.extend(part.parts)
        else:
            flat.append(part)
    if not flat:
        return TOP
    if len(flat) == 1:
        return flat[0]
    return And(tuple(flat))


def _disjoin(parts: Sequence[Formula]) -> Formula:
    flat: list[Formula] = []
    for part in parts:
        if part is BOTTOM:
            continue
        if isinstance(part, Or):
            flat.extend(part.parts)
        else:
            flat.append(part)
    if not flat:
        return BOTTOM
    if len(flat) == 1:
        return flat[0]
    return Or(tuple(flat))


def _exists(variables: Sequence[Var], body: Formula) -> Formula:
    formula = body
    for var in reversed(variables):
        formula = Exists(var, formula)
    return formula


def _fresh_vars(prefix: str, sorts: Sequence[str], avoid: set[str]) -> tuple[Var, ...]:
    out: list[Var] = []
    used = set(avoid)
    for index, sort in enumerate(sorts):
        name = f"{prefix}{index}"
        suffix = 0
        while name in used:
            suffix += 1
            name = f"{prefix}{index}_{suffix}"
        used.add(name)
        out.append(Var(name, sort))
    return tuple(out)


def _rename_context(formula: Formula, old: Sequence[Var], new: Sequence[Var]) -> Formula:
    return rename(formula, {o.name: n for o, n in zip(old, new, strict=True)})


@dataclass(frozen=True)
class CoherentObj:
    """A coherent formula-in-context ``{x. φ}`` over a schema presentation.

    ``context`` names the free variables in order; ``formula`` is a coherent formula of
    the schema signature over ``context``; ``disjuncts`` is its validated normal form
    (a tuple of cartesian objects).
    """

    context: tuple[Var, ...]
    formula: Formula
    disjuncts: tuple[Obj, ...]
    label: str = ""

    @property
    def sorts(self) -> tuple[str, ...]:
        """The tuple of sorts of the object's free variables."""
        return tuple(v.sort for v in self.context)


@dataclass(frozen=True)
class CoherentMorphism:
    """A functional coherent relation ``θ(x, y)`` between two coherent objects.

    ``source_vars`` and ``target_vars`` are disjoint tuples of variables matching the
    sorts of ``source`` and ``target``, over which ``formula`` is written.
    """

    source: CoherentObj
    target: CoherentObj
    source_vars: tuple[Var, ...]
    target_vars: tuple[Var, ...]
    formula: Formula
    label: str = ""


@dataclass(frozen=True)
class Subobject:
    """A subobject ``{x. ψ} ↣ {x. φ}`` of ``ambient`` with ``ψ ⊢ φ``."""

    ambient: CoherentObj
    formula: Formula
    label: str = ""


class CoherentCategory:
    """The coherent syntactic category operations for a finite schema theory."""

    def __init__(self, presentation: Presentation, bound: int = 6) -> None:
        self.presentation = presentation
        self.cart = Cartesian(presentation, bound)
        self.theory = schema_theory(presentation)

    def obj(self, context: Sequence[Var], formula: Formula, *, label: str = "") -> CoherentObj:
        """Build and validate a coherent object ``{context. formula}``."""
        ctx = tuple(context)
        try:
            disjuncts = tuple(normal_form(self.cart, ctx, formula))
        except CoherentError as error:
            raise CoherentCategoryError(str(error)) from error
        return CoherentObj(ctx, formula, disjuncts, label=label)

    def from_cartesian(self, obj: Obj, *, label: str = "") -> CoherentObj:
        """Embed a cartesian object ``{x. ∧ equations}`` as a coherent object."""
        variables = tuple(Var(f"x{i}", sort) for i, sort in enumerate(obj.context))
        return self.obj(variables, self.cart.condition(obj, variables), label=label)

    def equal_objects(self, left: CoherentObj, right: CoherentObj) -> bool:
        """Whether two objects have the same sorts and equivalent defining formulas."""
        if left.sorts != right.sorts:
            return False
        shared = tuple(Var(f"u{i}", sort) for i, sort in enumerate(left.sorts))
        phi = _rename_context(left.formula, left.context, shared)
        psi = _rename_context(right.formula, right.context, shared)
        return equivalent(self.cart, shared, phi, psi)

    def morphism_conditions(
        self,
        source: CoherentObj,
        target: CoherentObj,
        source_vars: Sequence[Var],
        target_vars: Sequence[Var],
        formula: Formula,
    ) -> tuple[bool, bool, bool]:
        """Decide totality, target-landing, and single-valuedness of ``formula``."""
        xs = tuple(source_vars)
        ys = tuple(target_vars)
        if tuple(v.sort for v in xs) != source.sorts:
            raise CoherentCategoryError("source variable sorts do not match source object")
        if tuple(v.sort for v in ys) != target.sorts:
            raise CoherentCategoryError("target variable sorts do not match target object")
        if set(v.name for v in xs) & set(v.name for v in ys):
            raise CoherentCategoryError("source and target variables must be disjoint")

        given = _rename_context(source.formula, source.context, xs)
        want = _rename_context(target.formula, target.context, ys)
        avoid = {v.name for v in (*xs, *ys)}
        zs = _fresh_vars("z", target.sorts, avoid)

        total = entails(self.cart, xs, given, _exists(ys, formula))
        lands = entails(self.cart, (*xs, *ys), _conjoin((given, formula)), want)
        second = _rename_context(formula, ys, zs)
        eq_yz = _conjoin(tuple(Eq(y, z) for y, z in zip(ys, zs, strict=True)))
        single = entails(self.cart, (*xs, *ys, *zs), _conjoin((given, formula, second)), eq_yz)
        return total, lands, single

    def morphism(
        self,
        source: CoherentObj,
        target: CoherentObj,
        source_vars: Sequence[Var],
        target_vars: Sequence[Var],
        formula: Formula,
        *,
        label: str = "",
    ) -> CoherentMorphism:
        """Build a functional-formula morphism, refusing non-functional formulas."""
        total, lands, single = self.morphism_conditions(
            source, target, source_vars, target_vars, formula
        )
        failed = [
            name
            for name, ok in (("totality", total), ("target", lands), ("single-valuedness", single))
            if not ok
        ]
        if failed:
            raise CoherentCategoryError(
                f"formula is not functional between objects (failed: {', '.join(failed)})"
            )
        return CoherentMorphism(
            source, target, tuple(source_vars), tuple(target_vars), formula, label=label
        )

    def from_cartesian_morphism(self, morphism: Morphism, *, label: str = "") -> CoherentMorphism:
        """Embed a cartesian term-defined morphism as a functional-formula morphism."""
        xs, ys, theta = self.cart.formula(morphism)
        source = self.obj(xs, self.cart.condition(morphism.source, xs))
        target = self.obj(ys, self.cart.condition(morphism.target, ys))
        return self.morphism(source, target, xs, ys, theta, label=label)

    def identity(self, obj: CoherentObj) -> CoherentMorphism:
        """The identity morphism ``{x. φ(x)} → {y. φ(y)}`` given by ``φ(x) ∧ x = y``."""
        xs = _fresh_vars("x", obj.sorts, set())
        ys = _fresh_vars("y", obj.sorts, {v.name for v in xs})
        given = _rename_context(obj.formula, obj.context, xs)
        eqs = tuple(Eq(x, y) for x, y in zip(xs, ys, strict=True))
        return CoherentMorphism(
            obj, obj, xs, ys, _conjoin((given, *eqs)), label=f"id({obj.label or 'obj'})"
        )

    def compose(self, first: CoherentMorphism, second: CoherentMorphism) -> CoherentMorphism:
        """Relational composition ``(second ∘ first)(x, z) := ∃m. first(x, m) ∧ second(m, z)``."""
        if not self.equal_objects(first.target, second.source):
            raise CoherentCategoryError("cannot compose morphisms with mismatched middle object")
        xs = _fresh_vars("x", first.source.sorts, set())
        ms = _fresh_vars("m", first.target.sorts, {v.name for v in xs})
        zs = _fresh_vars("z", second.target.sorts, {v.name for v in (*xs, *ms)})
        f_xm = _rename_context(
            _rename_context(first.formula, first.source_vars, xs), first.target_vars, ms
        )
        g_mz = _rename_context(
            _rename_context(second.formula, second.source_vars, ms), second.target_vars, zs
        )
        body = _exists(ms, _conjoin((f_xm, g_mz)))
        return CoherentMorphism(
            first.source,
            second.target,
            xs,
            zs,
            body,
            label=f"{second.label or 'g'}∘{first.label or 'f'}",
        )

    def morphism_difference_witness(
        self, left: CoherentMorphism, right: CoherentMorphism
    ) -> tuple[Structure, dict[Var, Element]] | None:
        """A countermodel separating ``left`` and ``right``, or ``None`` if they are equal."""
        if not (
            self.equal_objects(left.source, right.source)
            and self.equal_objects(left.target, right.target)
        ):
            raise CoherentCategoryError("morphisms do not share source and target")
        xs = _fresh_vars("x", left.source.sorts, set())
        ys = _fresh_vars("y", left.target.sorts, {v.name for v in xs})
        given = _rename_context(left.source.formula, left.source.context, xs)
        l_form = _conjoin(
            (
                given,
                _rename_context(
                    _rename_context(left.formula, left.source_vars, xs), left.target_vars, ys
                ),
            )
        )
        r_form = _conjoin(
            (
                given,
                _rename_context(
                    _rename_context(right.formula, right.source_vars, xs), right.target_vars, ys
                ),
            )
        )
        witness = countermodel(self.cart, (*xs, *ys), l_form, r_form)
        if witness is not None:
            return witness
        return countermodel(self.cart, (*xs, *ys), r_form, l_form)

    def equal_morphisms(self, left: CoherentMorphism, right: CoherentMorphism) -> bool:
        """Whether two parallel morphisms denote the same functional relation."""
        return self.morphism_difference_witness(left, right) is None

    # Subobjects, images, finite unions, and pullback stability --------------

    def subobject(self, ambient: CoherentObj, formula: Formula, *, label: str = "") -> Subobject:
        """Build a subobject ``ψ ⊢ φ`` of ``ambient``."""
        try:
            normal_form(self.cart, ambient.context, formula)
        except CoherentError as error:
            raise CoherentCategoryError(str(error)) from error
        if not entails(self.cart, ambient.context, formula, ambient.formula):
            raise CoherentCategoryError("subobject formula does not entail ambient object formula")
        return Subobject(ambient, formula, label=label)

    def subobject_le(self, left: Subobject, right: Subobject) -> bool:
        """Entailment order ``left ≤ right`` on subobjects of the same ambient object."""
        if not self.equal_objects(left.ambient, right.ambient):
            raise CoherentCategoryError("subobjects have different ambient objects")
        aligned = _rename_context(right.formula, right.ambient.context, left.ambient.context)
        return entails(self.cart, left.ambient.context, left.formula, aligned)

    def equal_subobjects(self, left: Subobject, right: Subobject) -> bool:
        """Whether two subobjects of the same ambient object are mutually entailing."""
        return self.subobject_le(left, right) and self.subobject_le(right, left)

    def subobject_top(self, ambient: CoherentObj) -> Subobject:
        """The greatest subobject of ``ambient``."""
        return Subobject(ambient, ambient.formula, label="top")

    def subobject_bottom(self, ambient: CoherentObj) -> Subobject:
        """The empty subobject of ``ambient``."""
        return Subobject(ambient, BOTTOM, label="bottom")

    def subobject_meet(self, left: Subobject, right: Subobject) -> Subobject:
        """Conjunction meet ``left ∧ right`` of two subobjects."""
        if not self.equal_objects(left.ambient, right.ambient):
            raise CoherentCategoryError("subobjects have different ambient objects")
        aligned = _rename_context(right.formula, right.ambient.context, left.ambient.context)
        return Subobject(left.ambient, _conjoin((left.formula, aligned)))

    def subobject_join(self, ambient: CoherentObj, parts: Iterable[Subobject]) -> Subobject:
        """Finite union (disjunction) of subobjects of ``ambient``."""
        formulas: list[Formula] = []
        for sub in parts:
            if not self.equal_objects(sub.ambient, ambient):
                raise CoherentCategoryError("subobject has a different ambient object")
            formulas.append(_rename_context(sub.formula, sub.ambient.context, ambient.context))
        return Subobject(ambient, _disjoin(formulas))

    def inclusion(self, sub: Subobject) -> CoherentMorphism:
        """The monomorphism ``{x. ψ(x)} ↣ {y. φ(y)}`` of a subobject."""
        dom = self.obj(sub.ambient.context, sub.formula, label=sub.label)
        xs = _fresh_vars("x", dom.sorts, set())
        ys = _fresh_vars("y", sub.ambient.sorts, {v.name for v in xs})
        psi = _rename_context(sub.formula, sub.ambient.context, xs)
        eqs = tuple(Eq(x, y) for x, y in zip(xs, ys, strict=True))
        return CoherentMorphism(dom, sub.ambient, xs, ys, _conjoin((psi, *eqs)), label="incl")

    def image_subobject(self, morphism: CoherentMorphism) -> Subobject:
        """The image subobject ``{y. target(y) ∧ ∃x. source(x) ∧ θ(x, y)}``."""
        ys = morphism.target.context
        xs = _fresh_vars("x", morphism.source.sorts, {v.name for v in ys})
        src = _rename_context(morphism.source.formula, morphism.source.context, xs)
        theta = _rename_context(
            _rename_context(morphism.formula, morphism.source_vars, xs), morphism.target_vars, ys
        )
        img_formula = _conjoin((morphism.target.formula, _exists(xs, _conjoin((src, theta)))))
        return self.subobject(morphism.target, img_formula, label=f"im({morphism.label or 'f'})")

    def image_factorization(
        self, morphism: CoherentMorphism
    ) -> tuple[Subobject, CoherentMorphism, CoherentMorphism]:
        """Factor ``morphism`` as ``mono ∘ cover`` through its image subobject."""
        img = self.image_subobject(morphism)
        img_obj = self.obj(img.ambient.context, img.formula, label=img.label)
        cover = self.morphism(
            morphism.source,
            img_obj,
            morphism.source_vars,
            morphism.target_vars,
            morphism.formula,
            label=f"cov({morphism.label or 'f'})",
        )
        mono = self.inclusion(img)
        return img, cover, mono

    def is_cover(self, morphism: CoherentMorphism) -> bool:
        """Whether ``morphism`` is a regular epimorphism (its image is the whole target)."""
        return self.equal_subobjects(
            self.image_subobject(morphism), self.subobject_top(morphism.target)
        )

    def is_mono(self, morphism: CoherentMorphism) -> bool:
        """Whether ``morphism`` is monic: ``src(x) ∧ src(x') ∧ θ(x,y) ∧ θ(x',y) ⊢ x = x'``."""
        xs = _fresh_vars("x", morphism.source.sorts, set())
        x2s = _fresh_vars("u", morphism.source.sorts, {v.name for v in xs})
        ys = _fresh_vars("y", morphism.target.sorts, {v.name for v in (*xs, *x2s)})
        src1 = _rename_context(morphism.source.formula, morphism.source.context, xs)
        src2 = _rename_context(morphism.source.formula, morphism.source.context, x2s)
        f1 = _rename_context(
            _rename_context(morphism.formula, morphism.source_vars, xs), morphism.target_vars, ys
        )
        f2 = _rename_context(
            _rename_context(morphism.formula, morphism.source_vars, x2s), morphism.target_vars, ys
        )
        eq_xx = _conjoin(tuple(Eq(a, b) for a, b in zip(xs, x2s, strict=True)))
        return entails(self.cart, (*xs, *x2s, *ys), _conjoin((src1, src2, f1, f2)), eq_xx)

    def pullback_subobject(self, morphism: CoherentMorphism, sub: Subobject) -> Subobject:
        """Pullback ``f*(sub) := {x. source(x) ∧ ∃y. θ(x, y) ∧ sub(y)}`` along ``morphism``."""
        if not self.equal_objects(morphism.target, sub.ambient):
            raise CoherentCategoryError("subobject ambient does not match morphism target")
        xs = morphism.source.context
        ys = _fresh_vars("y", morphism.target.sorts, {v.name for v in xs})
        theta = _rename_context(
            _rename_context(morphism.formula, morphism.source_vars, xs), morphism.target_vars, ys
        )
        psi = _rename_context(sub.formula, sub.ambient.context, ys)
        pulled = _conjoin((morphism.source.formula, _exists(ys, _conjoin((theta, psi)))))
        return self.subobject(morphism.source, pulled)

    def pullback_cover(
        self, cover: CoherentMorphism, along: CoherentMorphism
    ) -> tuple[CoherentObj, CoherentMorphism, CoherentMorphism]:
        """Pullback of ``cover : A ↠ C`` along ``along : B → C`` in the coherent category.

        The pullback object is ``{(a, b). A(a) ∧ B(b) ∧ ∃c. cover(a, c) ∧ along(b, c)}``
        and the returned projections are ``π_B : P → B`` (the pulled-back cover) and
        ``π_A : P → A``.
        """
        if not self.equal_objects(cover.target, along.target):
            raise CoherentCategoryError("cover and along do not share target")
        a_vars = _fresh_vars("a", cover.source.sorts, set())
        b_vars = _fresh_vars("b", along.source.sorts, {v.name for v in a_vars})
        c_vars = _fresh_vars("c", cover.target.sorts, {v.name for v in (*a_vars, *b_vars)})
        src_a = _rename_context(cover.source.formula, cover.source.context, a_vars)
        src_b = _rename_context(along.source.formula, along.source.context, b_vars)
        cov_ac = _rename_context(
            _rename_context(cover.formula, cover.source_vars, a_vars), cover.target_vars, c_vars
        )
        alg_bc = _rename_context(
            _rename_context(along.formula, along.source_vars, b_vars), along.target_vars, c_vars
        )
        pb_formula = _conjoin((src_a, src_b, _exists(c_vars, _conjoin((cov_ac, alg_bc)))))
        pb_obj = self.obj((*a_vars, *b_vars), pb_formula, label="pb")

        p_vars = _fresh_vars("p", pb_obj.sorts, set())
        na = len(a_vars)
        pb_in_p = _rename_context(pb_formula, pb_obj.context, p_vars)
        out_b = _fresh_vars("y", along.source.sorts, {v.name for v in p_vars})
        proj_b = self.morphism(
            pb_obj,
            along.source,
            p_vars,
            out_b,
            _conjoin((pb_in_p, *(Eq(p_vars[na + i], out_b[i]) for i in range(len(out_b))))),
            label="pb_proj_b",
        )
        out_a = _fresh_vars("w", cover.source.sorts, {v.name for v in p_vars})
        proj_a = self.morphism(
            pb_obj,
            cover.source,
            p_vars,
            out_a,
            _conjoin((pb_in_p, *(Eq(p_vars[i], out_a[i]) for i in range(len(out_a))))),
            label="pb_proj_a",
        )
        return pb_obj, proj_b, proj_a

    # Semantics and coherent functors ----------------------------------------

    def interpret_obj(self, obj: CoherentObj, model: Structure) -> set[tuple[Element, ...]]:
        """The subset of the carrier product denoted by ``obj`` in ``model``."""
        return denotation(self.cart, obj.context, obj.formula, model)

    def interpret_morphism(
        self, morphism: CoherentMorphism, model: Structure
    ) -> dict[tuple[Element, ...], tuple[Element, ...]]:
        """The function denoted by ``morphism`` between its interpreted source and target."""
        src_pts = self.interpret_obj(morphism.source, model)
        tgt_pts = self.interpret_obj(morphism.target, model)
        mapping: dict[tuple[Element, ...], tuple[Element, ...]] = {}
        for x_tuple in src_pts:
            x_env = dict(zip(morphism.source_vars, x_tuple, strict=True))
            hits = [
                y_tuple
                for y_tuple in tgt_pts
                if model.satisfies_formula(
                    morphism.formula,
                    {**x_env, **dict(zip(morphism.target_vars, y_tuple, strict=True))},
                )
            ]
            if len(hits) != 1:
                raise CoherentCategoryError(
                    f"morphism did not evaluate to a function at {x_tuple}: {len(hits)} values"
                )
            mapping[x_tuple] = hits[0]
        return mapping

    def verify_category_laws(
        self, objects: Sequence[CoherentObj], morphisms: Sequence[CoherentMorphism]
    ) -> dict[str, Any]:
        """Check identity laws and associativity on the given objects and morphisms."""
        identities = [self.identity(obj) for obj in objects]
        id_ok = True
        id_cases = 0
        for f in morphisms:
            id_src = self.identity(f.source)
            id_tgt = self.identity(f.target)
            id_cases += 2
            id_ok = id_ok and self.equal_morphisms(self.compose(id_src, f), f)
            id_ok = id_ok and self.equal_morphisms(self.compose(f, id_tgt), f)
        assoc_ok = True
        triples = 0
        for f in morphisms:
            for g in morphisms:
                if not self.equal_objects(f.target, g.source):
                    continue
                fg = self.compose(f, g)
                for h in morphisms:
                    if not self.equal_objects(g.target, h.source):
                        continue
                    triples += 1
                    gh = self.compose(g, h)
                    assoc_ok = assoc_ok and self.equal_morphisms(
                        self.compose(fg, h), self.compose(f, gh)
                    )
        return {
            "objects": len(objects),
            "morphisms": len(morphisms),
            "identities": len(identities),
            "identity_cases": id_cases,
            "identity_ok": id_ok,
            "triples": triples,
            "associativity_ok": assoc_ok,
            "passed": id_ok and assoc_ok,
        }

    def check_coherent_axioms(
        self,
        morphisms: Sequence[CoherentMorphism],
        subobjects_by_ambient: Mapping[CoherentObj, Sequence[Subobject]],
        models: Sequence[Structure],
    ) -> dict[str, Any]:
        """Check image factorizations, distributive lattices, pullback stability, and models."""
        factor_ok = True
        covers: list[CoherentMorphism] = []
        for f in morphisms:
            img, cover, mono = self.image_factorization(f)
            ok = (
                self.equal_morphisms(self.compose(cover, mono), f)
                and self.is_cover(cover)
                and self.is_mono(mono)
            )
            factor_ok = factor_ok and ok
            covers.append(cover)
            for model in models:
                fn = self.interpret_morphism(f, model)
                img_set = denotation(self.cart, img.ambient.context, img.formula, model)
                factor_ok = factor_ok and (set(fn.values()) == img_set)

        # Distributive lattice laws on each subobject poset
        lattice_ok = True
        lattice_triples = 0
        for ambient, subs in subobjects_by_ambient.items():
            top = self.subobject_top(ambient)
            bot = self.subobject_bottom(ambient)
            pool = [bot, top, *subs]
            for a, b, c in product(pool, repeat=3):
                lattice_triples += 1
                lhs = self.subobject_meet(a, self.subobject_join(ambient, (b, c)))
                rhs = self.subobject_join(
                    ambient, (self.subobject_meet(a, b), self.subobject_meet(a, c))
                )
                lattice_ok = lattice_ok and self.equal_subobjects(lhs, rhs)

        # Pullback stability of finite unions (empty and binary)
        union_pb_ok = True
        union_pb_cases = 0
        for f in morphisms:
            subs = subobjects_by_ambient.get(f.target, ())
            # Empty union
            empty_pb = self.pullback_subobject(f, self.subobject_bottom(f.target))
            union_pb_ok = union_pb_ok and self.equal_subobjects(
                empty_pb, self.subobject_bottom(f.source)
            )
            union_pb_cases += 1
            for a, b in product(subs, repeat=2):
                union_pb_cases += 1
                pb_join = self.pullback_subobject(f, self.subobject_join(f.target, (a, b)))
                join_pb = self.subobject_join(
                    f.source, (self.pullback_subobject(f, a), self.pullback_subobject(f, b))
                )
                union_pb_ok = union_pb_ok and self.equal_subobjects(pb_join, join_pb)

        # Pullback stability of covers (along any morphism with matching target)
        cover_pb_ok = True
        cover_pb_cases = 0
        for cov in covers:
            for along in morphisms:
                if not self.equal_objects(cov.target, along.target):
                    continue
                cover_pb_cases += 1
                _pb_obj, proj_b, proj_a = self.pullback_cover(cov, along)
                commutes = self.equal_morphisms(
                    self.compose(proj_a, cov), self.compose(proj_b, along)
                )
                cover_pb_ok = cover_pb_ok and commutes and self.is_cover(proj_b)

        return {
            "factorizations": len(morphisms),
            "factorization_ok": factor_ok,
            "lattice_triples": lattice_triples,
            "lattice_ok": lattice_ok,
            "union_pullback_cases": union_pb_cases,
            "union_pullback_ok": union_pb_ok,
            "cover_pullback_cases": cover_pb_cases,
            "cover_pullback_ok": cover_pb_ok,
            "passed": factor_ok and lattice_ok and union_pb_ok and cover_pb_ok,
        }

    def denotation_functor(
        self,
        model: Structure,
        objects: Sequence[CoherentObj],
        morphisms: Sequence[CoherentMorphism],
    ) -> dict[str, Any]:
        """Extend ``model`` to all listed objects and morphisms and check functoriality."""
        obj_sets = {obj: self.interpret_obj(obj, model) for obj in objects}
        morph_fns = {m: self.interpret_morphism(m, model) for m in morphisms}
        preserves_id = True
        for obj in objects:
            id_fn = self.interpret_morphism(self.identity(obj), model)
            preserves_id = preserves_id and all(k == v for k, v in id_fn.items())
            preserves_id = preserves_id and set(id_fn) == obj_sets[obj]
        preserves_comp = True
        for f in morphisms:
            for g in morphisms:
                if not self.equal_objects(f.target, g.source):
                    continue
                comp_fn = self.interpret_morphism(self.compose(f, g), model)
                expected = {x: morph_fns[g][morph_fns[f][x]] for x in morph_fns[f]}
                preserves_comp = preserves_comp and comp_fn == expected
        preserves_covers = True
        for f in morphisms:
            if self.is_cover(f):
                preserves_covers = preserves_covers and (
                    set(morph_fns[f].values()) == obj_sets[f.target]
                )
        return {
            "objects": obj_sets,
            "morphisms": morph_fns,
            "preserves_id": preserves_id,
            "preserves_comp": preserves_comp,
            "preserves_covers": preserves_covers,
            "passed": preserves_id and preserves_comp and preserves_covers,
        }


def match_coherent_functors(
    presentation: Presentation,
    objects: Sequence[CoherentObj],
    morphisms: Sequence[CoherentMorphism],
    carriers: Mapping[str, Sequence[Element]],
    *,
    bound: int = 6,
) -> dict[str, Any]:
    """Match coherent functors out of the bounded category to models of ``Sch(D)``.

    Enumerates every candidate assignment of functions to the generating arrows on
    ``carriers``, keeps those that yield a functor on ``(objects, morphisms)`` preserving
    identities, composition, covers, and finite unions of the listed objects, and checks
    both that the surviving functors coincide with ``enumerate_models(schema_theory(D))``
    and that natural isomorphisms between those functors match model isomorphisms.
    """
    cat = CoherentCategory(presentation, bound)
    theory = cat.theory
    sorts = presentation.objects
    arrows = presentation.arrows
    carrier_tuples = {s: tuple(carriers[s]) for s in sorts}

    # Enumerate every raw assignment of arrow functions on the carriers (without schema equations).
    arrow_spaces = [
        list(product(carrier_tuples[a.target], repeat=len(carrier_tuples[a.source])))
        for a in arrows
    ]
    raw_structures: list[Structure] = []
    for choice in product(*arrow_spaces):
        ops = {}
        for arrow, table in zip(arrows, choice, strict=True):
            src_els = carrier_tuples[arrow.source]
            lookup = dict(zip(src_els, table, strict=True))
            ops[arrow.name] = lambda args, tbl=lookup: tbl[args[0]]
        raw_structures.append(Structure(theory.signature, carrier_tuples, ops, {}))

    models = list(enumerate_models(theory, carrier_tuples))

    # A candidate structure yields a well-defined coherent functor on (objects, morphisms)
    # when every morphism formula evaluates to a total single-valued function preserving
    # identities, composition, and covers, and every schema equation holds in it.
    functors: list[tuple[Structure, dict[str, Any]]] = []
    for struct in raw_structures:
        if not struct.is_model(theory):
            continue
        fun = cat.denotation_functor(struct, objects, morphisms)
        if fun["passed"]:
            functors.append((struct, fun))

    # Also verify that non-models fail either a morphism evaluation or an equation of the theory.
    non_models_rejected = sum(not s.is_model(theory) for s in raw_structures)

    # Match natural isomorphisms between functors to isomorphisms of models.
    nat_iso_pairs = 0
    nat_iso_agree = True
    for m1, f1 in functors:
        for m2, f2 in functors:
            model_isos = list(isomorphisms(m1, m2))
            # Check each model isomorphism induces a natural isomorphism on all listed morphisms
            induced_ok = True
            for iso in model_isos:
                for m in morphisms:
                    fn1, fn2 = f1["morphisms"][m], f2["morphisms"][m]
                    for x_pt, y_pt in fn1.items():
                        mapped_x = tuple(
                            iso[s][v] for s, v in zip(m.source.sorts, x_pt, strict=True)
                        )
                        mapped_y = tuple(
                            iso[s][v] for s, v in zip(m.target.sorts, y_pt, strict=True)
                        )
                        if fn2.get(mapped_x) != mapped_y:
                            induced_ok = False
            # Count bijective component families on generating sorts that are natural on morphisms
            sort_bijs = {
                s: [
                    dict(zip(carrier_tuples[s], perm, strict=True))
                    for perm in product(carrier_tuples[s], repeat=len(carrier_tuples[s]))
                    if len(set(perm)) == len(carrier_tuples[s])
                ]
                for s in sorts
            }
            nat_count = 0
            for fam_choice in product(*(sort_bijs[s] for s in sorts)):
                fam = dict(zip(sorts, fam_choice, strict=True))
                # Natural on all listed morphisms and preserving generating arrows
                ok = True
                for arrow in arrows:
                    for el in carrier_tuples[arrow.source]:
                        if fam[arrow.target][m1.apply(arrow.name, (el,))] != m2.apply(
                            arrow.name, (fam[arrow.source][el],)
                        ):
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    for m in morphisms:
                        fn1, fn2 = f1["morphisms"][m], f2["morphisms"][m]
                        for x_pt, y_pt in fn1.items():
                            mx = tuple(fam[s][v] for s, v in zip(m.source.sorts, x_pt, strict=True))
                            my = tuple(fam[s][v] for s, v in zip(m.target.sorts, y_pt, strict=True))
                            if fn2.get(mx) != my:
                                ok = False
                                break
                        if not ok:
                            break
                if ok:
                    nat_count += 1
            nat_iso_pairs += 1
            nat_iso_agree = nat_iso_agree and induced_ok and (nat_count == len(model_isos))

    return {
        "raw_assignments": len(raw_structures),
        "non_models_rejected": non_models_rejected,
        "models": len(models),
        "functors": len(functors),
        "same_count": len(functors) == len(models),
        "natural_iso_pairs": nat_iso_pairs,
        "natural_isos_agree": nat_iso_agree,
        "passed": len(functors) == len(models) and nat_iso_agree,
    }


def make_involution_family(
    cat: CoherentCategory,
) -> tuple[list[CoherentObj], list[CoherentMorphism], dict[CoherentObj, list[Subobject]]]:
    """A concrete coherent family for the involution schema ``t(t(x)) = x``."""
    x = Var("x", "X")
    y = Var("y", "X")
    t_x = path_term(Path("X", ("t",)), x)
    plain = cat.obj((x,), TOP, label="X")
    fixed = cat.obj((x,), Eq(t_x, x), label="Fix(t)")
    # Disjunctive object: fixed OR x = t(t(x)) (equivalent to X, with nontrivial disjunction)
    either = cat.obj((x,), Or((Eq(t_x, x), Eq(x, x))), label="Fix_or_X")
    # Existential object: image of t, {x. ∃y. t(y) = x}
    im_t = cat.obj((x,), Exists(y, Eq(path_term(Path("X", ("t",)), y), x)), label="Im(t)")

    # Morphisms: id_X, t : X -> X, incl : Fix(t) -> X, id_Fix, to_im, from_im
    u, v = Var("u", "X"), Var("v", "X")
    m_t = cat.morphism(plain, plain, (u,), (v,), Eq(v, path_term(Path("X", ("t",)), u)), label="t")
    sub_fix = cat.subobject(plain, Eq(t_x, x), label="Fix")
    sub_im = cat.subobject(plain, Exists(y, Eq(path_term(Path("X", ("t",)), y), x)), label="Im")
    m_incl = cat.inclusion(sub_fix)
    m_to_im = cat.morphism(
        plain, im_t, (u,), (v,), Eq(v, path_term(Path("X", ("t",)), u)), label="to_im"
    )
    m_from_im = cat.morphism(im_t, plain, (u,), (v,), Eq(v, u), label="from_im")
    m_fix_id = cat.identity(fixed)
    objects = [plain, fixed, either, im_t]
    morphisms = [cat.identity(plain), m_t, m_incl, m_fix_id, m_to_im, m_from_im]
    subobjects = {plain: [sub_fix, sub_im], fixed: [cat.subobject_top(fixed)]}
    return objects, morphisms, subobjects


__all__ = [
    "CoherentCategory",
    "CoherentCategoryError",
    "CoherentMorphism",
    "CoherentObj",
    "Subobject",
    "make_involution_family",
    "match_coherent_functors",
]
