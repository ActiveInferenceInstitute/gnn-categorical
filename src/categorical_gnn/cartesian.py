"""The finite-limit part of the syntactic category of a schema theory.

:mod:`categorical_gnn.syntactic` builds the term category of ``Sch(D)``: one-variable
contexts and morphisms given by terms. This module adds contexts with several variables
and objects cut out by equations, which is what products and equalizers need.

An **object** is a context, a tuple of sorts, with a finite conjunction of equations
between terms. Every operation of a schema theory is unary, so a term is a variable of
the context followed by a path, and the terms over a context are finitely many when the
category of the schema is finite. The equations of an object generate a congruence on
those terms: the smallest equivalence relation that contains them and is closed under
applying an arrow. The quotient is the **presented model** of the object. It is a model
of the schema theory, and two terms are equal in it exactly when the equations of the
object and of the schema force them to be equal in every model, because every assignment
of the variables in a model that satisfies the equations extends to a homomorphism out
of the presented model.

A **morphism** from an object ``A`` to an object ``B`` is given by one term over the
context of ``A`` for each variable of ``B``, up to equality in the presented model of
``A``, such that the equations of ``B`` hold of those terms. It is the formula
``y_1 = t_1(x) ∧ … ∧ y_m = t_m(x)`` together with the equations of ``A``, which
:meth:`Cartesian.formula` writes out. Composition is substitution.

This is the part of the syntactic category on the objects given by conjunctions of
equations, with the morphisms that terms define. Three things are not built or checked
here. The syntactic category of a coherent theory also has objects given by
disjunctions and existential quantifiers. A morphism of the syntactic category is a
class of provably functional formulas, and that every such formula between these
objects is equivalent to one given by terms is a statement about the logic that this
module does not check. And the universal properties of the products and equalizers
built here are checked against a listed family of objects (:func:`check`), not proved.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from .category import CategoryError, Path, Presentation
from .logic import TOP, And, Eq, Exists, Formula, Sequent, Var
from .schema import path_term, schema_theory
from .structures import Element, Structure, homomorphisms, table_structure
from .syntactic import TermCategory, term_category

type Term = tuple[int, Path]


class CartesianError(ValueError):
    """An object or a morphism is not well formed."""


@dataclass(frozen=True)
class Obj:
    """A context with a conjunction of equations between terms over it.

    Two objects are equal as values when they are written the same way. Objects written
    differently can be isomorphic, for example by listing an equation in the other
    direction, and they then have the same presented model.
    """

    context: tuple[str, ...]
    equations: tuple[tuple[Term, Term], ...] = ()


@dataclass(frozen=True)
class Morphism:
    """A morphism: one term over the source's context for each variable of the target.

    Each term is the chosen representative of its class in the presented model of the
    source, so two morphisms are equal exactly when they are equal as values.
    """

    source: Obj
    target: Obj
    terms: tuple[Term, ...]


@dataclass(frozen=True)
class PresentedModel:
    """The model presented by an object: the classes of terms, by sort.

    ``elements`` lists the representative of each class under its sort. ``root`` sends
    every term over the context to the representative of its class.
    """

    elements: Mapping[str, tuple[Term, ...]]
    root: Mapping[Term, Term]


class Cartesian:
    """The objects and morphisms described in the module docstring, for one schema."""

    def __init__(self, presentation: Presentation, bound: int = 6) -> None:
        self.presentation = presentation
        self.category: TermCategory = term_category(presentation, bound)
        self._order = {m: i for i, m in enumerate(self.category.morphisms)}
        self._models: dict[Obj, PresentedModel] = {}

    # Objects ---------------------------------------------------------------------

    def term(self, context: Sequence[str], variable: int, path: Path | None = None) -> Term:
        """A term over a context: a variable followed by a path, reduced."""
        if not 0 <= variable < len(context):
            raise CartesianError(f"the context has no variable {variable}")
        sort = context[variable]
        path = Path(sort) if path is None else path
        if path.start != sort:
            raise CartesianError(
                f"a path from {path.start} cannot follow a variable of sort {sort}"
            )
        try:
            return (variable, self.category.reduce(path))
        except CategoryError as error:
            raise CartesianError(str(error)) from error

    def obj(self, context: Iterable[str], equations: Iterable[tuple[Term, Term]] = ()) -> Obj:
        """An object, with every term reduced and every equation checked for sorts."""
        sorts = tuple(context)
        if unknown := [s for s in sorts if s not in self.presentation.objects]:
            raise CartesianError(f"{unknown[0]} is not a sort of {self.presentation.name}")
        reduced = []
        for left, right in equations:
            a, b = self.term(sorts, *left), self.term(sorts, *right)
            if self.sort(a) != self.sort(b):
                raise CartesianError("an equation relates terms of different sorts")
            reduced.append((a, b))
        return Obj(sorts, tuple(reduced))

    def sort(self, term: Term) -> str:
        return self.category.end(term[1])

    def _key(self, term: Term) -> tuple[int, int, int]:
        return (term[0], len(term[1].arrows), self._order[term[1]])

    def model(self, obj: Obj) -> PresentedModel:
        """The presented model of an object: its terms up to the congruence of its equations."""
        if obj in self._models:
            return self._models[obj]
        terms = [
            (i, m)
            for i, sort in enumerate(obj.context)
            for m in self.category.morphisms
            if m.start == sort
        ]
        parent = {t: t for t in terms}

        def find(t: Term) -> Term:
            while parent[t] != t:
                parent[t] = parent[parent[t]]
                t = parent[t]
            return t

        def union(a: Term, b: Term) -> bool:
            a, b = find(a), find(b)
            if a == b:
                return False
            first, second = sorted((a, b), key=self._key)
            parent[second] = first
            return True

        for left, right in obj.equations:
            union(left, right)
        arrows = self.presentation.arrows
        changed = True
        while changed:
            changed = False
            for t in terms:
                r = find(t)
                if r == t:
                    continue
                for arrow in arrows:
                    if arrow.source == self.sort(t):
                        moved = union(
                            (t[0], self.category.step[(t[1], arrow.name)]),
                            (r[0], self.category.step[(r[1], arrow.name)]),
                        )
                        changed = changed or moved
        root = {t: find(t) for t in terms}
        elements = {
            sort: tuple(t for t in terms if root[t] == t and self.sort(t) == sort)
            for sort in self.presentation.objects
        }
        built = PresentedModel(elements, root)
        self._models[obj] = built
        return built

    def along(self, obj: Obj, term: Term, path: Path) -> Term:
        """A path applied to an element of the presented model of an object."""
        if path.start != self.sort(term):
            raise CartesianError("the path does not start at the sort of the term")
        return self.model(obj).root[(term[0], self.category.compose(term[1], path))]

    def structure(self, obj: Obj) -> Structure:
        """The presented model of an object as a structure for the schema theory."""
        model = self.model(obj)
        tables: dict[str, dict[tuple[Element, ...], Element]] = {
            arrow.name: {
                (t,): self.along(obj, t, Path(arrow.source, (arrow.name,)))
                for t in model.elements[arrow.source]
            }
            for arrow in self.presentation.arrows
        }
        return table_structure(
            schema_theory(self.presentation).signature, dict(model.elements), tables
        )

    # Morphisms -------------------------------------------------------------------

    def morphism(self, source: Obj, target: Obj, terms: Iterable[Term]) -> Morphism:
        """A morphism given by a term for each target variable, checked and normalized."""
        model = self.model(source)
        chosen = tuple(model.root[self.term(source.context, *t)] for t in terms)
        if len(chosen) != len(target.context):
            raise CartesianError("a morphism needs one term for each variable of the target")
        for term, sort in zip(chosen, target.context, strict=True):
            if self.sort(term) != sort:
                raise CartesianError(f"a term of sort {self.sort(term)} is given for {sort}")
        for (k, p), (j, q) in target.equations:
            if self.along(source, chosen[k], p) != self.along(source, chosen[j], q):
                raise CartesianError("the terms do not satisfy an equation of the target")
        return Morphism(source, target, chosen)

    def homs(self, source: Obj, target: Obj) -> tuple[Morphism, ...]:
        """Every morphism from one object to another."""
        model = self.model(source)
        found = []
        for chosen in product(*(model.elements[sort] for sort in target.context)):
            if all(
                self.along(source, chosen[k], p) == self.along(source, chosen[j], q)
                for (k, p), (j, q) in target.equations
            ):
                found.append(Morphism(source, target, tuple(chosen)))
        return tuple(found)

    def identity(self, obj: Obj) -> Morphism:
        return self.morphism(obj, obj, [(i, Path(sort)) for i, sort in enumerate(obj.context)])

    def compose(self, first: Morphism, second: Morphism) -> Morphism:
        """``first`` followed by ``second``: the terms of ``second`` with ``first`` substituted."""
        if first.target != second.source:
            raise CartesianError("the morphisms do not compose")
        terms = [self.along(first.source, first.terms[k], path) for k, path in second.terms]
        return self.morphism(first.source, second.target, terms)

    # Limits ----------------------------------------------------------------------

    def terminal(self) -> Obj:
        return Obj(())

    def product(self, left: Obj, right: Obj) -> tuple[Obj, Morphism, Morphism]:
        """The product of two objects with its projections: the contexts side by side."""
        shift = len(left.context)
        moved = tuple(((k + shift, p), (j + shift, q)) for (k, p), (j, q) in right.equations)
        both = Obj(left.context + right.context, left.equations + moved)
        first = self.morphism(both, left, [(i, Path(s)) for i, s in enumerate(left.context)])
        second = self.morphism(
            both, right, [(i + shift, Path(s)) for i, s in enumerate(right.context)]
        )
        return both, first, second

    def equalizer(self, f: Morphism, g: Morphism) -> tuple[Obj, Morphism]:
        """The equalizer of two parallel morphisms with its inclusion: the source with the
        equations that the two agree."""
        if (f.source, f.target) != (g.source, g.target):
            raise CartesianError("the morphisms are not parallel")
        extra = tuple((a, b) for a, b in zip(f.terms, g.terms, strict=True) if a != b)
        equal = Obj(f.source.context, f.source.equations + extra)
        inclusion = self.morphism(
            equal, f.source, [(i, Path(s)) for i, s in enumerate(f.source.context)]
        )
        return equal, inclusion

    def pullback(self, f: Morphism, g: Morphism) -> tuple[Obj, Morphism, Morphism]:
        """The pullback of two morphisms into one object, with its projections: the
        product of the sources with the equations that the two agree."""
        if f.target != g.target:
            raise CartesianError("the morphisms do not have the same target")
        both, first, second = self.product(f.source, g.source)
        shift = len(f.source.context)
        extra = tuple((a, (b[0] + shift, b[1])) for a, b in zip(f.terms, g.terms, strict=True))
        pulled = Obj(both.context, both.equations + extra)
        return (
            pulled,
            self.morphism(pulled, f.source, first.terms),
            self.morphism(pulled, g.source, second.terms),
        )

    # Formulas --------------------------------------------------------------------

    def _variables(self, obj: Obj, letter: str) -> tuple[Var, ...]:
        return tuple(Var(f"{letter}{i}", sort) for i, sort in enumerate(obj.context))

    def condition(self, obj: Obj, variables: Sequence[Var]) -> Formula:
        """The conjunction of the equations of an object, in given variables."""
        parts = [
            Eq(path_term(p, variables[k]), path_term(q, variables[j]))
            for (k, p), (j, q) in obj.equations
        ]
        return And(tuple(parts)) if parts else TOP

    def _theta(self, morphism: Morphism, xs: Sequence[Var], ys: Sequence[Var]) -> Formula:
        parts: list[Formula] = [
            Eq(path_term(p, xs[k]), path_term(q, xs[j]))
            for (k, p), (j, q) in morphism.source.equations
        ]
        parts += [Eq(ys[i], path_term(path, xs[k])) for i, (k, path) in enumerate(morphism.terms)]
        return And(tuple(parts)) if parts else TOP

    def formula(self, morphism: Morphism) -> tuple[tuple[Var, ...], tuple[Var, ...], Formula]:
        """A morphism as a formula ``θ(x, y)``: the equations of the source, and each ``y``
        equal to its term in ``x``."""
        xs = self._variables(morphism.source, "x")
        ys = self._variables(morphism.target, "y")
        return xs, ys, self._theta(morphism, xs, ys)

    def functional_sequents(self, morphism: Morphism) -> tuple[Sequent, Sequent, Sequent]:
        """The three sequents that say ``θ`` is a functional relation from source to target:
        it is total on the source, it lands in the target, and it is single-valued."""
        xs, ys, theta = self.formula(morphism)
        zs = self._variables(morphism.target, "z")
        total: Formula = theta
        for y in reversed(ys):
            total = Exists(y, total)
        both = And((theta, self._theta(morphism, xs, zs)))
        same: Formula = And(tuple(Eq(y, z) for y, z in zip(ys, zs, strict=True))) if ys else TOP
        return (
            Sequent(xs, self.condition(morphism.source, xs), total, "functional:total"),
            Sequent((*xs, *ys), theta, self.condition(morphism.target, ys), "functional:lands"),
            Sequent((*xs, *ys, *zs), both, same, "functional:single"),
        )

    # Semantics -------------------------------------------------------------------

    def _apply(self, model: Structure, path: Path, element: Element) -> Element:
        for name in path.arrows:
            element = model.apply(name, (element,))
        return element

    def interpret(self, obj: Obj, model: Structure) -> tuple[tuple[Element, ...], ...]:
        """The set an object denotes in a model: the tuples that satisfy its equations,
        found by listing every tuple."""
        return tuple(
            values
            for values in product(*(model.elements(sort) for sort in obj.context))
            if all(
                self._apply(model, p, values[k]) == self._apply(model, q, values[j])
                for (k, p), (j, q) in obj.equations
            )
        )

    def interpret_morphism(
        self, morphism: Morphism, model: Structure
    ) -> dict[tuple[Element, ...], tuple[Element, ...]]:
        """The function a morphism denotes in a model, on the tuples of its source."""
        return {
            values: tuple(self._apply(model, path, values[k]) for k, path in morphism.terms)
            for values in self.interpret(morphism.source, model)
        }


def check(
    presentation: Presentation,
    objects: Sequence[Obj],
    models: Sequence[Structure],
    bound: int = 6,
) -> dict[str, Any]:
    """Check the construction on a family of objects and a list of models.

    Every statement is checked over ``objects`` and the morphisms between them, and
    nowhere else. Products, equalizers and pullbacks of objects of the family are built
    only to test their universal property against the family; their own presented
    models, laws and denotations are not checked unless they are in the family.

    * ``presented_models``: each presented model is a model of the schema theory.
    * ``term_category``: on one-variable objects without equations the morphisms and
      their composites are those of the term category.
    * ``laws``: identities are neutral and composition is associative.
    * ``products``: for each pair and each test object ``C``, sending a morphism into the
      product to its two composites with the projections is a bijection onto pairs.
    * ``equalizers``: for each parallel pair and each test object ``C``, composing with
      the inclusion is a bijection from the morphisms into the equalizer onto the
      morphisms that the pair agrees on. ``equalizer_distinct`` counts the cases in
      which the two morphisms differ.
    * ``pullbacks``: for each pair of morphisms into one object from objects with one
      variable each, and each test object ``C``, sending a morphism into the pullback to
      its composites with the projections is a bijection onto the pairs that agree after
      the two morphisms.
    * ``terminal``: each object has exactly one morphism to the empty context.
    * ``semantics``: in each model, the tuples an object denotes are as many as the
      homomorphisms out of its presented model, the function of an identity is the
      identity, the function of a composite is the composite of the functions, and the
      three functional sequents of every morphism hold.

    The counts say how many cases each check ran over.
    """
    cart = Cartesian(presentation, bound)
    theory = schema_theory(presentation)
    family = list(dict.fromkeys(objects))
    homs = {(a, b): cart.homs(a, b) for a in family for b in family}
    result: dict[str, Any] = {"objects": len(family), "morphisms": sum(map(len, homs.values()))}

    result["presented_models"] = all(cart.structure(a).is_model(theory) for a in family)

    category = cart.category
    plain = {s: Obj((s,)) for s in presentation.objects}
    agree = True
    for x, a in plain.items():
        for y, b in plain.items():
            found = cart.homs(a, b)
            agree = agree and {m.terms[0][1] for m in found} == set(category.hom(x, y))
            for c in plain.values():
                for f in found:
                    for g in cart.homs(b, c):
                        composite = cart.compose(f, g).terms[0][1]
                        agree = agree and composite == category.compose(
                            f.terms[0][1], g.terms[0][1]
                        )
    result["term_category"] = agree

    laws, triples = True, 0
    for (a, b), fs in homs.items():
        for f in fs:
            laws = laws and cart.compose(cart.identity(a), f) == f
            laws = laws and cart.compose(f, cart.identity(b)) == f
            for c in family:
                for g in homs[(b, c)]:
                    for d in family:
                        for h in homs[(c, d)]:
                            triples += 1
                            laws = laws and cart.compose(cart.compose(f, g), h) == cart.compose(
                                f, cart.compose(g, h)
                            )
    result["laws"], result["triples"] = laws, triples

    products, product_cases = True, 0
    for a in family:
        for b in family:
            both, first, second = cart.product(a, b)
            for c in family:
                product_cases += 1
                pairs = [
                    (cart.compose(h, first), cart.compose(h, second)) for h in cart.homs(c, both)
                ]
                wanted = {(f, g) for f in homs[(c, a)] for g in homs[(c, b)]}
                products = products and len(set(pairs)) == len(pairs) and set(pairs) == wanted
    result["products"], result["product_cases"] = products, product_cases

    equalizers, equalizer_cases, equalizer_distinct = True, 0, 0
    for (a, _b), fs in homs.items():
        for f in fs:
            for g in fs:
                equal, inclusion = cart.equalizer(f, g)
                for c in family:
                    equalizer_cases += 1
                    equalizer_distinct += f != g
                    through = [cart.compose(h, inclusion) for h in cart.homs(c, equal)]
                    agreeing = {h for h in homs[(c, a)] if cart.compose(h, f) == cart.compose(h, g)}
                    equalizers = (
                        equalizers
                        and len(set(through)) == len(through)
                        and set(through) == agreeing
                    )
    result["equalizers"], result["equalizer_cases"] = equalizers, equalizer_cases
    result["equalizer_distinct"] = equalizer_distinct

    pullbacks, pullback_cases = True, 0
    single = [a for a in family if len(a.context) == 1]
    for a in single:
        for b in single:
            for target in family:
                for f in homs[(a, target)]:
                    for g in homs[(b, target)]:
                        pulled, first, second = cart.pullback(f, g)
                        for c in family:
                            pullback_cases += 1
                            cones = [
                                (cart.compose(h, first), cart.compose(h, second))
                                for h in cart.homs(c, pulled)
                            ]
                            commuting = {
                                (u, v)
                                for u in homs[(c, a)]
                                for v in homs[(c, b)]
                                if cart.compose(u, f) == cart.compose(v, g)
                            }
                            pullbacks = (
                                pullbacks
                                and len(set(cones)) == len(cones)
                                and set(cones) == commuting
                            )
    result["pullbacks"], result["pullback_cases"] = pullbacks, pullback_cases

    result["terminal"] = all(len(cart.homs(a, cart.terminal())) == 1 for a in family)

    semantics, semantic_cases = True, 0
    for model in models:
        for a in family:
            presented = cart.structure(a)
            maps = sum(1 for _ in homomorphisms(presented, model))
            semantics = semantics and maps == len(cart.interpret(a, model))
            semantics = semantics and cart.interpret_morphism(cart.identity(a), model) == {
                values: values for values in cart.interpret(a, model)
            }
        for (_a, b), fs in homs.items():
            for f in fs:
                semantic_cases += 1
                function = cart.interpret_morphism(f, model)
                semantics = semantics and set(function.values()) <= set(cart.interpret(b, model))
                semantics = semantics and all(
                    model.satisfies(sequent) for sequent in cart.functional_sequents(f)
                )
                for c in family:
                    for g in homs[(b, c)]:
                        after = cart.interpret_morphism(g, model)
                        composed = cart.interpret_morphism(cart.compose(f, g), model)
                        semantics = semantics and composed == {
                            values: after[image] for values, image in function.items()
                        }
    result["semantics"], result["semantic_cases"] = semantics, semantic_cases
    result["models"] = len(models)
    result["passed"] = all(
        result[key]
        for key in (
            "presented_models",
            "term_category",
            "laws",
            "products",
            "equalizers",
            "pullbacks",
            "terminal",
            "semantics",
        )
    )
    return result


def examples() -> list[tuple[Presentation, list[Obj], list[Structure]]]:
    """The schemas, families of objects and models that the ledger's check runs over.

    An involution with the object of its fixed points and the graph of the map; a map of
    order three with its fixed points; and a commuting square with the object of pairs
    that agree in the corner. That object is the pullback of the two maps into the corner
    as :meth:`Cartesian.pullback` builds it, and :func:`check` tests the universal
    property of every such pullback against the family. The models
    are every model on three points for the first two and on two points for each sort of
    the square.
    """
    from .category import Arrow
    from .structures import enumerate_models

    involution = Presentation(
        "Involution", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t")), Path("X")),)
    )
    order3 = Presentation(
        "Order3", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t", "t")), Path("X")),)
    )
    square = Presentation(
        "Square",
        ("A", "B", "C", "D"),
        (Arrow("f", "A", "B"), Arrow("g", "B", "D"), Arrow("h", "A", "C"), Arrow("k", "C", "D")),
        ((Path("A", ("f", "g")), Path("A", ("h", "k"))),),
    )
    t = Path("X", ("t",))
    cases = []
    for presentation in (involution, order3):
        cart = Cartesian(presentation)
        family = [
            cart.obj(("X",)),
            cart.obj(("X",), [((0, t), (0, Path("X")))]),
            cart.obj(("X", "X")),
            cart.obj(("X", "X"), [((0, t), (1, Path("X")))]),
            cart.terminal(),
        ]
        models = list(enumerate_models(schema_theory(presentation), {"X": (0, 1, 2)}))
        cases.append((presentation, family, models))
    cart = Cartesian(square)
    family = [cart.obj((sort,)) for sort in "ABCD"]
    family.append(cart.obj(("B", "C"), [((0, Path("B", ("g",))), (1, Path("C", ("k",))))]))
    models = list(enumerate_models(schema_theory(square), {name: (0, 1) for name in "ABCD"}))
    cases.append((square, family, models))
    return cases


__all__ = [
    "Cartesian",
    "CartesianError",
    "Morphism",
    "Obj",
    "PresentedModel",
    "Term",
    "check",
    "examples",
]
