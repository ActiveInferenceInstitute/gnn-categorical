"""Finitely presented categories, set-valued functors and natural transformations.

A functorial database schema is a small category and an instance is a functor from it
to sets (Spivak, "Functorial Data Migration", arXiv:1009.1166). A schema is given here
by generating arrows and path equations. The category it presents is the free category
on the arrows modulo the equations, and a functor out of it is exactly an assignment
on generators that respects the equations.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import product

from .structures import Element


class CategoryError(ValueError):
    """A presentation, functor or transformation is not well formed."""


@dataclass(frozen=True, slots=True)
class Arrow:
    """A generating arrow."""

    name: str
    source: str
    target: str


@dataclass(frozen=True, slots=True)
class Path:
    """A composable string of generators in the order they are applied.

    The empty path at an object is its identity.
    """

    start: str
    arrows: tuple[str, ...] = ()


@dataclass(frozen=True)
class Presentation:
    """A finite presentation of a category by generators and path equations."""

    name: str
    objects: tuple[str, ...]
    arrows: tuple[Arrow, ...] = ()
    equations: tuple[tuple[Path, Path], ...] = ()

    def __post_init__(self) -> None:
        if len(set(self.objects)) != len(self.objects):
            raise CategoryError("an object is listed twice")
        names = [arrow.name for arrow in self.arrows]
        if len(set(names)) != len(names):
            raise CategoryError("an arrow is listed twice")
        for arrow in self.arrows:
            if {arrow.source, arrow.target} - set(self.objects):
                raise CategoryError(f"arrow {arrow.name} leaves the listed objects")
        for left, right in self.equations:
            if left.start != right.start or self.end(left) != self.end(right):
                raise CategoryError("an equation relates paths that are not parallel")

    @cached_property
    def arrow_table(self) -> dict[str, Arrow]:
        return {arrow.name: arrow for arrow in self.arrows}

    def end(self, path: Path) -> str:
        """Return the target of a path, checking that it composes."""
        if path.start not in self.objects:
            raise CategoryError(f"path starts at the unknown object {path.start}")
        at = path.start
        for name in path.arrows:
            arrow = self.arrow_table.get(name)
            if arrow is None or arrow.source != at:
                raise CategoryError(f"path does not compose at {name}")
            at = arrow.target
        return at


@dataclass(frozen=True)
class Instance:
    """A functor from a presented category to finite sets, given on generators."""

    presentation: Presentation
    sets: Mapping[str, tuple[Element, ...]]
    maps: Mapping[str, Mapping[Element, Element]]

    def __post_init__(self) -> None:
        schema = self.presentation
        if set(self.sets) != set(schema.objects) or set(self.maps) != set(schema.arrow_table):
            raise CategoryError("an instance assigns a set to each object and a map to each arrow")
        for arrow in schema.arrows:
            mapping = self.maps[arrow.name]
            if set(mapping) != set(self.sets[arrow.source]) or not set(mapping.values()) <= set(
                self.sets[arrow.target]
            ):
                raise CategoryError(f"{arrow.name} is not a function between its sets")
        for left, right in schema.equations:
            for element in self.sets[left.start]:
                if self.along(left, element) != self.along(right, element):
                    raise CategoryError(
                        f"the instance breaks an equation of {schema.name} at {element!r}"
                    )

    def along(self, path: Path, element: Element) -> Element:
        """Transport an element along a path."""
        for name in path.arrows:
            element = self.maps[name][element]
        return element


def is_natural(
    source: Instance, target: Instance, components: Mapping[str, Mapping[Element, Element]]
) -> bool:
    """Whether object-indexed functions form a natural transformation.

    Naturality on generators implies naturality on every composite.
    """
    schema = source.presentation
    if schema != target.presentation:
        raise CategoryError("a transformation relates instances of one schema")
    for obj in schema.objects:
        component = components[obj]
        if set(component) != set(source.sets[obj]) or not set(component.values()) <= set(
            target.sets[obj]
        ):
            return False
    return all(
        components[arrow.target][source.maps[arrow.name][x]]
        == target.maps[arrow.name][components[arrow.source][x]]
        for arrow in schema.arrows
        for x in source.sets[arrow.source]
    )


def natural_transformations(
    source: Instance, target: Instance
) -> Iterator[dict[str, dict[Element, Element]]]:
    """Enumerate the natural transformations between two finite instances."""
    objects = source.presentation.objects
    choices = [
        [
            dict(zip(source.sets[obj], image, strict=True))
            for image in product(target.sets[obj], repeat=len(source.sets[obj]))
        ]
        for obj in objects
    ]
    for combination in product(*choices):
        components = dict(zip(objects, combination, strict=True))
        if is_natural(source, target, components):
            yield components


def enumerate_instances(
    presentation: Presentation, sets: Mapping[str, tuple[Element, ...]]
) -> Iterator[Instance]:
    """Enumerate every instance of a schema on fixed finite sets."""
    choices = [
        [
            dict(zip(sets[arrow.source], image, strict=True))
            for image in product(sets[arrow.target], repeat=len(sets[arrow.source]))
        ]
        for arrow in presentation.arrows
    ]
    names = [arrow.name for arrow in presentation.arrows]
    for combination in product(*choices):
        try:
            yield Instance(presentation, sets, dict(zip(names, combination, strict=True)))
        except CategoryError:
            continue
