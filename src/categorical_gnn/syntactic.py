"""The term category of a schema theory, built explicitly when it is finite.

The schema theory ``Sch(D)`` of a presented category ``D`` has one sort for each object,
one unary operation for each arrow and one equation for each path equation. Its terms in
one variable are the paths of ``D``, and two terms are provably equal exactly when the
paths are identified by the congruence the equations generate. The **term category** has
the sorts as objects and, as morphisms from ``X`` to ``Y``, the terms of sort ``Y`` in one
variable of sort ``X`` up to provable equality. It is the part of the syntactic category
of ``Sch(D)`` on the contexts with one variable and the morphisms given by terms. The
whole syntactic category also has contexts with several variables and objects given by
formulas. :mod:`categorical_gnn.cartesian` builds the ones given by equations.

:func:`term_category` builds the term category when it is finite: it lists the paths up
to a bound, identifies them by the equations applied in every context, and then checks
that what it built is the presented category and not a coarser or finer quotient.
:func:`functors` lists the functors from it to finite sets, each as a function for every
morphism, and :func:`match_models` compares them with the models of the schema theory,
which is Theorem 3.1 of arXiv:2604.15100 on this fragment.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import product

from .category import Arrow, CategoryError, Path, Presentation
from .schema import schema_theory
from .structures import Element, enumerate_models, operation_table


@dataclass(frozen=True)
class TermCategory:
    """A finite category given by one path for each morphism and a composition table.

    ``morphisms`` lists the chosen representative of every morphism, shortest first.
    ``step`` sends a morphism and a generating arrow that starts where it ends to the
    morphism of the longer path. Every other composite is a fold of ``step``.
    """

    presentation: Presentation
    morphisms: tuple[Path, ...]
    step: Mapping[tuple[Path, str], Path]

    def end(self, path: Path) -> str:
        return self.presentation.end(path)

    def identity(self, obj: str) -> Path:
        return Path(obj)

    def reduce(self, path: Path) -> Path:
        """The morphism a path denotes."""
        self.presentation.end(path)
        at = Path(path.start)
        for name in path.arrows:
            at = self.step[(at, name)]
        return at

    def compose(self, first: Path, second: Path) -> Path:
        """The morphism ``first`` followed by ``second``."""
        if self.end(first) != second.start:
            raise CategoryError("the morphisms do not compose")
        return self.reduce(Path(first.start, (*first.arrows, *second.arrows)))

    def hom(self, source: str, target: str) -> tuple[Path, ...]:
        return tuple(m for m in self.morphisms if m.start == source and self.end(m) == target)


def _paths(presentation: Presentation, length: int) -> list[Path]:
    """Every composable path with at most ``length`` arrows, shortest first."""
    by_source: dict[str, list[Arrow]] = {obj: [] for obj in presentation.objects}
    for arrow in presentation.arrows:
        by_source[arrow.source].append(arrow)
    level = [(Path(obj), obj) for obj in presentation.objects]
    paths = [path for path, _ in level]
    for _ in range(length):
        level = [
            (Path(path.start, (*path.arrows, arrow.name)), arrow.target)
            for path, at in level
            for arrow in by_source[at]
        ]
        paths += [path for path, _ in level]
    return paths


def term_category(presentation: Presentation, bound: int = 6) -> TermCategory:
    """Build the term category of ``Sch(presentation)`` from the paths of at most ``bound`` arrows.

    The paths are identified by the equations, applied with any path before and any
    path after. If every path of ``bound`` arrows is identified with a shorter one, the
    category is finite and the classes are its morphisms. The result is then checked:
    following a representative's own arrows gives that representative back, and each
    equation holds after every morphism. With those two checks the result is the
    presented category itself. Every path equals its fold in the presented category,
    because only the equations were used; and the folds form a category in which the
    equations hold, so the presented category maps onto them, and two representatives
    that the presented category identifies would be one.

    A schema whose category is infinite, or needs longer paths than ``bound`` to be
    seen finite, raises :class:`~categorical_gnn.category.CategoryError`.
    """
    if bound < 1:
        raise CategoryError("the bound must be at least one")
    paths = _paths(presentation, bound)
    parent = {path: path for path in paths}

    def find(path: Path) -> Path:
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    def union(left: Path, right: Path) -> None:
        a, b = find(left), find(right)
        if a != b:
            # Keep the shorter path, and the earlier one among equals, as the root.
            first, second = sorted((a, b), key=lambda p: (len(p.arrows), paths.index(p)))
            parent[second] = first

    for left, right in presentation.equations:
        end = presentation.end(left)
        longest = max(len(left.arrows), len(right.arrows))
        for before in paths:
            if presentation.end(before) != left.start:
                continue
            for after in paths:
                if after.start != end:
                    continue
                if len(before.arrows) + longest + len(after.arrows) > bound:
                    continue
                union(
                    Path(before.start, (*before.arrows, *left.arrows, *after.arrows)),
                    Path(before.start, (*before.arrows, *right.arrows, *after.arrows)),
                )
    if any(len(find(path).arrows) == bound for path in paths if len(path.arrows) == bound):
        raise CategoryError(
            f"{presentation.name}: a path of {bound} arrows is not identified with a shorter "
            "one, so the category is infinite or the bound is too small"
        )
    morphisms = tuple(dict.fromkeys(find(path) for path in paths))
    step = {
        (morphism, arrow.name): find(Path(morphism.start, (*morphism.arrows, arrow.name)))
        for morphism in morphisms
        for arrow in presentation.arrows
        if presentation.end(morphism) == arrow.source
    }
    built = TermCategory(presentation, morphisms, step)
    for morphism in morphisms:
        if built.reduce(morphism) != morphism:
            raise CategoryError(f"{presentation.name}: the bound {bound} is too small")
    for left, right in presentation.equations:
        for morphism in morphisms:
            if presentation.end(morphism) != left.start:
                continue
            if built.compose(morphism, left) != built.compose(morphism, right):
                raise CategoryError(f"{presentation.name}: the bound {bound} is too small")
    return built


type Functor = dict[Path, dict[Element, Element]]


def functors(category: TermCategory, sets: Mapping[str, tuple[Element, ...]]) -> Iterator[Functor]:
    """Every functor from a term category to the given finite sets.

    A functor is listed as a function for every morphism. The candidates are all
    choices of a function for every generating arrow, each extended to every morphism
    along its representative. A candidate is kept when the extension respects
    composition: the function of ``m`` followed by an arrow is the function of the
    arrow after the function of ``m``. Identities go to identities by construction.
    """
    presentation = category.presentation
    choices = [
        [
            dict(zip(sets[arrow.source], image, strict=True))
            for image in product(sets[arrow.target], repeat=len(sets[arrow.source]))
        ]
        for arrow in presentation.arrows
    ]
    names = [arrow.name for arrow in presentation.arrows]
    for combination in product(*choices):
        generators = dict(zip(names, combination, strict=True))
        images: Functor = {}
        for morphism in category.morphisms:
            mapping = {x: x for x in sets[morphism.start]}
            for name in morphism.arrows:
                mapping = {x: generators[name][y] for x, y in mapping.items()}
            images[morphism] = mapping
        if all(
            images[target] == {x: generators[name][y] for x, y in images[morphism].items()}
            for (morphism, name), target in category.step.items()
        ):
            yield images


def match_models(
    presentation: Presentation, sets: Mapping[str, tuple[Element, ...]], bound: int = 6
) -> dict[str, int | bool]:
    """Compare the functors out of the term category with the models of the schema theory.

    Theorem 3.1 of arXiv:2604.15100 says the two correspond. Here both sides are listed
    on the given finite sets, and ``same`` says that reading each functor on the
    generating arrows gives exactly the operation tables of the models, each once.
    """
    category = term_category(presentation, bound)
    arrows = [arrow.name for arrow in presentation.arrows]

    def key(tables: Mapping[str, Mapping[Element, Element]]) -> tuple[object, ...]:
        return tuple(tuple(sorted(tables[name].items(), key=repr)) for name in arrows)

    listed = [
        key(
            {
                name: functor[category.reduce(Path(presentation.arrow_table[name].source, (name,)))]
                for name in arrows
            }
        )
        for functor in functors(category, sets)
    ]
    models = [
        key({name: {x: y for (x,), y in operation_table(model, name).items()} for name in arrows})
        for model in enumerate_models(schema_theory(presentation), sets)
    ]
    return {
        "morphisms": len(category.morphisms),
        "functors": len(listed),
        "models": len(models),
        "same": len(set(listed)) == len(listed) and set(listed) == set(models),
    }


__all__ = ["Functor", "TermCategory", "functors", "match_models", "term_category"]
