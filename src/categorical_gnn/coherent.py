"""Coherent formulas over a schema theory: normal forms, entailment and functional relations.

:mod:`categorical_gnn.cartesian` handles objects given by conjunctions of equations. This
module adds the formulas that a coherent theory allows: equations between terms, truth,
falsity, conjunction, disjunction and existential quantification. Every operation of
``Sch(D)`` is unary, so a term is a variable under nested operations, which is a variable
and a path of ``D``.

**Normal form.** Every such formula is equivalent to a finite disjunction of
existential-conjunctive formulas ``∃w. e_1 ∧ … ∧ e_k``: conjunction distributes over
disjunction and an existential quantifier commutes with disjunction after renaming its
variable apart. :func:`normal_form` returns each disjunct as a cartesian
:class:`~categorical_gnn.cartesian.Obj`: its context is the given variables followed by
the quantified ones, and its equations are the conjuncts. Falsity is the empty list and
truth is one disjunct with no extra variables and no equations.

**Entailment.** :func:`entails` decides whether a premise entails a conclusion in every
set-valued model of ``Sch(D)``. For each disjunct of the premise it takes the presented
model of that object and the assignment that sends each context variable to its own
class, and evaluates the conclusion there. The premise entails the conclusion exactly
when every disjunct passes. The reason: an assignment in any model that satisfies a
disjunct extends to a homomorphism out of the presented model of that disjunct, and
homomorphisms preserve coherent formulas, so the conclusion transfers from the generic
assignment to the given one. Conversely the presented model is itself a model in which
the disjunct holds of the generic assignment, so a failure there is a counter-model.

Scope. What is decided is truth in all set-valued models. That this is provability in
coherent logic is the completeness theorem for coherent logic, which the project cites
and does not prove here. The candidate relations of :func:`candidates` are a bounded
enumeration, so the check of :func:`check` that every provably functional candidate is
defined by a term is an instance check over the stated candidates and not a proof that
every functional formula is term-defined. The syntactic category is not built here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any
from weakref import WeakKeyDictionary

from .cartesian import Cartesian, CartesianError, Morphism, Obj
from .category import Path, Presentation
from .logic import (
    BOTTOM,
    TOP,
    And,
    App,
    Bottom,
    Eq,
    Exists,
    Formula,
    Or,
    Sequent,
    Term,
    Top,
    Var,
)
from .schema import path_term, schema_theory
from .structures import Element, Structure, enumerate_models

type Assignment = dict[Var, Element]
type Located = tuple[int, Path]


class CoherentError(ValueError):
    """A formula is not a coherent formula of the schema signature over its context."""


# Scope and typing -------------------------------------------------------------------


def _scope(cart: Cartesian, context: Sequence[Var]) -> dict[str, tuple[int, str]]:
    """The variables of a context by name, each with its index and sort."""
    if not all(isinstance(v, Var) for v in context):
        raise CoherentError("a context is a sequence of variables")
    names = [v.name for v in context]
    if len(set(names)) != len(names):
        raise CoherentError("a variable is listed twice in the context")
    for v in context:
        if v.sort not in cart.presentation.objects:
            raise CoherentError(f"{v.sort} is not a sort of {cart.presentation.name}")
    return {v.name: (i, v.sort) for i, v in enumerate(context)}


def _locate(cart: Cartesian, term: Term, scope: Mapping[str, tuple[int, str]]) -> Located:
    """A term as a variable id and a path, checking the signature and the sorts."""
    if isinstance(term, Var):
        found = scope.get(term.name)
        if found is None:
            raise CoherentError(f"the variable {term.name} is not in scope")
        if found[1] != term.sort:
            raise CoherentError(f"{term.name} has sort {found[1]} in scope, not {term.sort}")
        return found[0], Path(term.sort)
    if not isinstance(term, App):
        raise CoherentError(f"not a term of the schema signature: {term!r}")
    arrow = cart.presentation.arrow_table.get(term.op)
    if arrow is None:
        raise CoherentError(f"{term.op} is not an operation of {cart.presentation.name}")
    if len(term.args) != 1:
        raise CoherentError(f"{term.op} is unary")
    index, inner = _locate(cart, term.args[0], scope)
    if cart.presentation.end(inner) != arrow.source:
        raise CoherentError(f"{term.op} does not apply to a term of sort {_end(cart, inner)}")
    return index, Path(inner.start, (*inner.arrows, term.op))


def _end(cart: Cartesian, path: Path) -> str:
    return cart.presentation.end(path)


def _validate(cart: Cartesian, formula: Formula, scope: Mapping[str, tuple[int, str]]) -> None:
    """Refuse anything that is not a coherent formula of the signature over the scope."""
    if isinstance(formula, Top | Bottom):
        return
    if isinstance(formula, Eq):
        a, b = _locate(cart, formula.left, scope), _locate(cart, formula.right, scope)
        if _end(cart, a[1]) != _end(cart, b[1]):
            raise CoherentError("an equation relates terms of different sorts")
        return
    if isinstance(formula, And | Or):
        for part in formula.parts:
            _validate(cart, part, scope)
        return
    if isinstance(formula, Exists):
        if formula.var.sort not in cart.presentation.objects:
            raise CoherentError(f"{formula.var.sort} is not a sort of {cart.presentation.name}")
        _validate(cart, formula.body, {**scope, formula.var.name: (-1, formula.var.sort)})
        return
    raise CoherentError(f"not a coherent formula of the schema signature: {formula!r}")


# Normal form ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Disjunct:
    """Quantified variable ids and conjoined equations, before indices are assigned."""

    fresh: tuple[int, ...]
    equations: tuple[tuple[Located, Located], ...]


class _Normalizer:
    def __init__(self, cart: Cartesian, context: Sequence[Var]) -> None:
        self.cart = cart
        self.context = tuple(context)
        _scope(cart, self.context)
        self.sorts: dict[int, str] = {i: v.sort for i, v in enumerate(context)}
        self.counter = len(context)

    def run(self, formula: Formula) -> list[Obj]:
        scope = _scope(self.cart, self.context)
        _validate(self.cart, formula, scope)
        n = len(self.context)
        built = []
        for disjunct in self.walk(formula, scope):
            order = [*range(n), *disjunct.fresh]
            index = {ident: place for place, ident in enumerate(order)}
            equations = [((index[a[0]], a[1]), (index[b[0]], b[1])) for a, b in disjunct.equations]
            try:
                built.append(self.cart.obj([self.sorts[i] for i in order], equations))
            except CartesianError as error:
                raise CoherentError(str(error)) from error
        return built

    def walk(self, formula: Formula, scope: Mapping[str, tuple[int, str]]) -> list[_Disjunct]:
        if isinstance(formula, Top):
            return [_Disjunct((), ())]
        if isinstance(formula, Eq):
            left = _locate(self.cart, formula.left, scope)
            right = _locate(self.cart, formula.right, scope)
            return [_Disjunct((), ((left, right),))]
        if isinstance(formula, And):
            joined = [_Disjunct((), ())]
            for part in formula.parts:
                joined = [
                    _Disjunct(a.fresh + b.fresh, a.equations + b.equations)
                    for a in joined
                    for b in self.walk(part, scope)
                ]
            return joined
        if isinstance(formula, Or):
            return [d for part in formula.parts for d in self.walk(part, scope)]
        if isinstance(formula, Exists):
            ident = self.counter
            self.counter += 1
            self.sorts[ident] = formula.var.sort
            inner = {**scope, formula.var.name: (ident, formula.var.sort)}
            return [
                _Disjunct((ident, *d.fresh), d.equations) for d in self.walk(formula.body, inner)
            ]
        return []  # Bottom: validation has refused everything else


def normal_form(cart: Cartesian, context: Sequence[Var], formula: Formula) -> list[Obj]:
    """The disjuncts of a coherent formula over a context, each as a cartesian object.

    The context of a disjunct object is the given variables, in order, followed by the
    existentially quantified variables, each renamed apart, in the order the quantifiers
    are met; its equations are the conjuncts. Falsity gives ``[]``; truth gives one
    object over the context alone with no equations. Disjuncts are not deduplicated, so
    ``Or((p, p))`` has two. Anything that is not a formula of the schema signature over
    the context, such as a predicate, an unknown operation, a term of the wrong sort or
    a free variable outside the context, raises :class:`CoherentError`.
    """
    return _Normalizer(cart, context).run(formula)


# Entailment -------------------------------------------------------------------------


@dataclass
class _Cache:
    structures: dict[Obj, Structure]
    forms: dict[tuple[tuple[Var, ...], Formula], tuple[Obj, ...]]


_CACHES: WeakKeyDictionary[Cartesian, _Cache] = WeakKeyDictionary()


def _cache(cart: Cartesian) -> _Cache:
    if cart not in _CACHES:
        _CACHES[cart] = _Cache({}, {})
    return _CACHES[cart]


def _structure(cart: Cartesian, obj: Obj) -> Structure:
    cache = _cache(cart).structures
    if obj not in cache:
        cache[obj] = cart.structure(obj)
    return cache[obj]


def _disjuncts(cart: Cartesian, context: tuple[Var, ...], formula: Formula) -> tuple[Obj, ...]:
    cache = _cache(cart).forms
    key = (context, formula)
    if key not in cache:
        cache[key] = tuple(normal_form(cart, context, formula))
    return cache[key]


def countermodel(
    cart: Cartesian,
    context: Sequence[Var],
    premise: Formula,
    conclusion: Formula,
) -> tuple[Structure, Assignment] | None:
    """A model and an assignment that satisfy the premise and not the conclusion, if any.

    It is the presented model of the first disjunct of the premise whose generic
    assignment fails the conclusion, so it is a model of ``Sch(D)``, and the caller can
    confirm it with ``structure.counterexample(Sequent(...))`` or ``satisfies_formula``.
    It is ``None`` when the premise entails the conclusion.
    """
    ctx = tuple(context)
    _validate(cart, conclusion, _scope(cart, ctx))
    for obj in _disjuncts(cart, ctx, premise):
        model = cart.model(obj)
        structure = _structure(cart, obj)
        generic: Assignment = {v: model.root[(i, Path(v.sort))] for i, v in enumerate(ctx)}
        if not structure.satisfies_formula(conclusion, generic):
            return structure, generic
    return None


def entails(cart: Cartesian, context: Sequence[Var], premise: Formula, conclusion: Formula) -> bool:
    """Whether the premise entails the conclusion in every set-valued model of ``Sch(D)``.

    For each disjunct of the premise's normal form, the presented model of that object is
    searched with its generic assignment, which sends each context variable to its own
    class. The premise entails the conclusion exactly when the conclusion holds at every
    such assignment. Any assignment in any model that satisfies a disjunct extends to a
    homomorphism out of that presented model, and homomorphisms preserve coherent
    formulas; conversely the presented model is a model in which the disjunct holds of
    the generic assignment. That truth in all models is provability is the completeness
    theorem of coherent logic, cited and not proved here.
    """
    return countermodel(cart, context, premise, conclusion) is None


def equivalent(cart: Cartesian, context: Sequence[Var], left: Formula, right: Formula) -> bool:
    """Whether each formula entails the other."""
    return entails(cart, context, left, right) and entails(cart, context, right, left)


# Images, unions and denotations -----------------------------------------------------


def image(cart: Cartesian, morphism: Morphism) -> tuple[tuple[Var, ...], Formula]:
    """The image of a morphism as a formula: ``∃x. θ(x, y)`` with its free variables ``y``.

    The pair is the variables of the target and the formula, built from
    :meth:`Cartesian.formula`. In any model it holds of exactly the values of the
    function the morphism denotes.
    """
    xs, ys, theta = cart.formula(morphism)
    body = theta
    for x in reversed(xs):
        body = Exists(x, body)
    return ys, body


def union(formulas: Iterable[Formula]) -> Or:
    """The disjunction of the formulas."""
    return Or(tuple(formulas))


def denotation(
    cart: Cartesian, context: Sequence[Var], formula: Formula, model: Structure
) -> set[tuple[Element, ...]]:
    """The tuples of a finite model, one value for each context variable, that satisfy it.

    Every tuple of the product of the carriers is listed and tested.
    """
    ctx = tuple(context)
    _validate(cart, formula, _scope(cart, ctx))
    return {
        values
        for values in product(*(model.elements(v.sort) for v in ctx))
        if model.satisfies_formula(formula, dict(zip(ctx, values, strict=True)))
    }


# Substitution -----------------------------------------------------------------------


def _names(formula: Formula) -> set[str]:
    found: set[str] = set()

    def term(t: Term) -> None:
        if isinstance(t, Var):
            found.add(t.name)
        else:
            for arg in t.args:
                term(arg)

    def walk(f: Formula) -> None:
        if isinstance(f, Eq):
            term(f.left)
            term(f.right)
        elif isinstance(f, And | Or):
            for part in f.parts:
                walk(part)
        elif isinstance(f, Exists):
            found.add(f.var.name)
            walk(f.body)

    walk(formula)
    return found


def _rename_term(term: Term, mapping: Mapping[str, Var]) -> Term:
    if isinstance(term, Var):
        return mapping.get(term.name, term)
    return App(term.op, tuple(_rename_term(arg, mapping) for arg in term.args))


def rename(formula: Formula, mapping: Mapping[str, Var]) -> Formula:
    """Replace free variables by name, renaming a quantified variable that would capture."""
    if isinstance(formula, Eq):
        return Eq(_rename_term(formula.left, mapping), _rename_term(formula.right, mapping))
    if isinstance(formula, And):
        return And(tuple(rename(part, mapping) for part in formula.parts))
    if isinstance(formula, Or):
        return Or(tuple(rename(part, mapping) for part in formula.parts))
    if isinstance(formula, Exists):
        bound = formula.var
        inner = {k: v for k, v in mapping.items() if k != bound.name}
        body = formula.body
        if bound.name in {v.name for v in inner.values()}:
            taken = _names(body) | set(mapping) | {v.name for v in inner.values()}
            n = 0
            while f"{bound.name}_{n}" in taken:
                n += 1
            fresh = Var(f"{bound.name}_{n}", bound.sort)
            body = rename(body, {bound.name: fresh})
            bound = fresh
        return Exists(bound, rename(body, inner))
    return formula


# Candidate relations and functionality ----------------------------------------------


def _single(obj: Obj) -> str:
    if len(obj.context) != 1:
        raise CoherentError("a relation here is between objects with one variable each")
    return obj.context[0]


def relation_variables(source: Obj, target: Obj) -> tuple[Var, Var]:
    """The variables ``x`` and ``y`` that a relation between one-variable objects uses."""
    return Var("x", _single(source)), Var("y", _single(target))


def functional_conditions(
    cart: Cartesian, source: Obj, target: Obj, theta: Formula
) -> tuple[bool, bool, bool]:
    """Whether ``θ(x, y)`` is total on the source, lands in the target and is single-valued.

    Each is an entailment, decided with :func:`entails`, under the equations of the
    source: ``cond(x) ⊢ ∃y. θ``, then ``cond(x) ∧ θ ⊢ cond'(y)``, then
    ``cond(x) ∧ θ(x, y) ∧ θ(x, z) ⊢ y = z``.
    """
    x, y = relation_variables(source, target)
    z = Var("z", y.sort)
    given = cart.condition(source, (x,))
    total = entails(cart, (x,), given, Exists(y, theta))
    lands = entails(cart, (x, y), And((given, theta)), cart.condition(target, (y,)))
    both = And((given, theta, rename(theta, {"y": z})))
    single = entails(cart, (x, y, z), both, Eq(y, z))
    return total, lands, single


def functional(cart: Cartesian, source: Obj, target: Obj, theta: Formula) -> bool:
    """Whether ``θ(x, y)`` is a functional relation from source to target."""
    return all(functional_conditions(cart, source, target, theta))


def term_defined(cart: Cartesian, source: Obj, target: Obj, theta: Formula) -> Morphism | None:
    """The morphism whose formula is equivalent to ``θ`` under the source's equations.

    It looks through the morphisms from source to target and returns the first whose
    formula ``cond(x) ∧ y = t(x)`` is equivalent to ``cond(x) ∧ θ(x, y)``, or ``None``.
    """
    x, y = relation_variables(source, target)
    given = cart.condition(source, (x,))
    wanted = And((given, theta))
    for morphism in cart.homs(source, target):
        (_, path) = morphism.terms[0]
        defined = And((given, Eq(y, path_term(path, x))))
        if equivalent(cart, (x, y), defined, wanted):
            return morphism
    return None


def candidates(
    cart: Cartesian,
    source: Obj,
    target: Obj,
    *,
    extra: bool = True,
    disjunctions: bool = True,
) -> list[Formula]:
    """A bounded list of candidate relations ``θ(x, y)`` between one-variable objects.

    ``x`` has the sort of the source and ``y`` that of the target; a term is a variable
    under a path of the schema, and an equation relates two distinct terms of one sort.
    The list holds, without repeats and in a fixed order:

    * the conjunctions of at most two equations between terms in ``x`` and ``y``, which
      include truth;
    * if ``extra``, for each sort one existentially quantified variable ``w`` of that
      sort and the conjunctions of one or two equations between terms in ``x``, ``y``
      and ``w``, at least one of which mentions ``w``;
    * if ``disjunctions``, the disjunctions of two distinct single equations between
      terms in ``x`` and ``y``. The operands are single equations without ``w`` so that
      the number of candidates stays small.

    The enumeration is a bound and says nothing about relations outside it.
    """
    x, y = relation_variables(source, target)
    paths = cart.category.morphisms

    def terms(var: Var) -> list[tuple[Var, Path]]:
        return [(var, p) for p in paths if p.start == var.sort]

    def atoms(pool: Sequence[tuple[Var, Path]]) -> list[Eq]:
        return [
            Eq(path_term(a[1], a[0]), path_term(b[1], b[0]))
            for a, b in combinations(pool, 2)
            if _end(cart, a[1]) == _end(cart, b[1])
        ]

    base = terms(x) + terms(y)
    plain = atoms(base)
    found: list[Formula] = [TOP, *plain]
    found += [And(pair) for pair in combinations(plain, 2)]
    if extra:
        for sort in cart.presentation.objects:
            w = Var("w", sort)
            equations = atoms(base + terms(w))
            uses = [eq for eq in equations if "w" in _names(eq)]
            found += [Exists(w, eq) for eq in uses]
            found += [
                Exists(w, And(pair))
                for pair in combinations(equations, 2)
                if any(eq in uses for eq in pair)
            ]
    if disjunctions:
        found += [Or(pair) for pair in combinations(plain, 2)]
    return list(dict.fromkeys(found))


# Check ------------------------------------------------------------------------------

_POOL = 12


def _pool(
    cart: Cartesian, family: Sequence[Obj], morphisms: Sequence[Morphism]
) -> list[tuple[tuple[Var, ...], list[Formula]]]:
    """Formulas to compare, grouped by context: the conditions and images of the family.

    Every formula found is returned; :func:`check` keeps the first ``_POOL`` of each
    context and reports how many it dropped.
    """
    grouped: dict[tuple[str, ...], tuple[tuple[Var, ...], list[Formula]]] = {}

    def slot(sorts: tuple[str, ...]) -> tuple[tuple[Var, ...], list[Formula]]:
        if sorts not in grouped:
            variables = tuple(Var(f"y{i}", s) for i, s in enumerate(sorts))
            grouped[sorts] = (variables, [TOP, BOTTOM])
        return grouped[sorts]

    for obj in family:
        variables, formulas = slot(obj.context)
        formulas.append(cart.condition(obj, variables))
    for morphism in morphisms:
        formulas = slot(morphism.target.context)[1]
        formulas.append(image(cart, morphism)[1])
    return [(v, list(dict.fromkeys(f))) for v, f in grouped.values()]


def check(
    presentation: Presentation,
    family: Sequence[Obj],
    models: Sequence[Structure],
    bound: int = 6,
) -> dict[str, Any]:
    """Check the coherent layer on a family of objects and a list of finite models.

    Formulas are drawn from the conditions of the objects of the family, the images of
    the morphisms between them, truth and falsity. For each context the first ``_POOL``
    are kept, and ``pool_dropped`` counts the rest; the disjunction of the first two
    kept formulas that are not truth or falsity is added, so that disjunctions occur as
    premises and as conclusions. The models are the listed ones together with every
    model on carriers of at most one element for each sort, which include the empty
    model; a sentence that asserts existence fails there. Every statement is checked
    over those formulas and models only.

    * ``sound``: whenever :func:`entails` says a pair of formulas over one context is
      entailed, the sequent holds in every model.
    * ``countermodels``: whenever it says no, the countermodel is a model of the schema
      theory, it satisfies the premise at its assignment and not the conclusion, and the
      ordinary sequent checker finds the sequent failing in it.
    * ``images``: in every model, the denotation of the image formula of a morphism is
      the set of values of the function the morphism denotes.
    * ``terms``: every candidate relation of :func:`candidates` between one-variable
      objects of the family that :func:`functional` accepts is equivalent to the formula
      of a morphism, found by :func:`term_defined`, and conversely the formula of every
      morphism between such objects is accepted and is matched to that morphism. This is
      an instance check over the stated candidates, not a proof that every functional
      formula is term-defined.
    * ``unions``: a disjunction is the least formula above its parts, as far as the
      formulas of the pool can tell: each part entails it, and it entails a formula of
      the pool exactly when both parts do.

    The counts say how many cases each check ran over.
    """
    cart = Cartesian(presentation, bound)
    theory = schema_theory(presentation)
    objects = list(dict.fromkeys(family))
    homs = [m for a in objects for b in objects for m in cart.homs(a, b)]
    result: dict[str, Any] = {"objects": len(objects), "morphisms": len(homs)}
    small = [
        model
        for sizes in product((0, 1), repeat=len(presentation.objects))
        for model in enumerate_models(
            theory,
            {
                sort: tuple(range(size))
                for sort, size in zip(presentation.objects, sizes, strict=True)
            },
        )
    ]
    every = [*models, *small]

    groups = []
    dropped = 0
    for variables, found in _pool(cart, objects, homs):
        kept = found[:_POOL]
        dropped += len(found) - len(kept)
        proper = [f for f in kept if f not in (TOP, BOTTOM)]
        if len(proper) >= 2:
            kept = [*kept, union(proper[:2])]
        groups.append((variables, kept))
    sound = refuted_ok = unions = True
    pairs = entailed = refuted = union_cases = 0
    for variables, formulas in groups:
        verdicts = {}
        for p, q in product(formulas, repeat=2):
            pairs += 1
            sequent = Sequent(variables, p, q)
            witness = countermodel(cart, variables, p, q)
            verdicts[(p, q)] = witness is None
            if witness is None:
                entailed += 1
                sound = sound and all(model.satisfies(sequent) for model in every)
            else:
                refuted += 1
                model, point = witness
                refuted_ok = (
                    refuted_ok
                    and model.is_model(theory)
                    and model.satisfies_formula(p, point)
                    and not model.satisfies_formula(q, point)
                    and not model.satisfies(sequent)
                )
        for p, q in product(formulas, repeat=2):
            either = union((p, q))
            unions = unions and entails(cart, variables, p, either)
            unions = unions and entails(cart, variables, q, either)
            for r in formulas:
                union_cases += 1
                unions = unions and entails(cart, variables, either, r) == (
                    verdicts[(p, r)] and verdicts[(q, r)]
                )
    result.update(
        pool_formulas=sum(len(f) for _, f in groups),
        pool_dropped=dropped,
        pairs=pairs,
        entailed=entailed,
        refuted=refuted,
        sound=sound,
        countermodels=refuted_ok,
        unions=unions,
        union_cases=union_cases,
    )

    images, image_cases = True, 0
    for morphism in homs:
        ys, formula = image(cart, morphism)
        for model in every:
            image_cases += 1
            wanted = set(cart.interpret_morphism(morphism, model).values())
            images = images and denotation(cart, ys, formula, model) == wanted
    result.update(images=images, image_cases=image_cases)

    total = accepted = matched = 0
    singles = [a for a in objects if len(a.context) == 1]
    for a in singles:
        for b in singles:
            for theta in candidates(cart, a, b):
                total += 1
                if functional(cart, a, b, theta):
                    accepted += 1
                    matched += term_defined(cart, a, b, theta) is not None
    converse, term_morphisms = True, 0
    for a in singles:
        for b in singles:
            x, y = relation_variables(a, b)
            for morphism in cart.homs(a, b):
                term_morphisms += 1
                theta = Eq(y, path_term(morphism.terms[0][1], x))
                converse = converse and functional(cart, a, b, theta)
                converse = converse and term_defined(cart, a, b, theta) == morphism
    result.update(
        candidates=total,
        functional=accepted,
        matched=matched,
        term_morphisms=term_morphisms,
        terms=matched == accepted and converse,
        models=len(every),
    )
    result["passed"] = all(
        result[key] for key in ("sound", "countermodels", "images", "terms", "unions")
    )
    return result


__all__ = [
    "CoherentError",
    "candidates",
    "check",
    "countermodel",
    "denotation",
    "entails",
    "equivalent",
    "functional",
    "functional_conditions",
    "image",
    "normal_form",
    "relation_variables",
    "rename",
    "term_defined",
    "union",
]
