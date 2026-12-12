"""Tie and fix declarations written in a GNN file.

GNN has no syntax for saying that two tensor entries are equal or that an entry has a
given value. This module defines one, carried in a section of its own:

    ## Tying
    # The transition does not depend on the action.
    B[0,0,0] = B[0,0,1]
    A[0,1] = A[1,0] = 0.0
    point B

The pinned GNN package accepts a file with this section, keeps its text and gives it no
meaning, so the section is an extension of this package and not part of GNN.
:func:`categorical_gnn.gnn_io.load` returns the text in ``GnnModel.tying``.

There are three kinds of line.

* ``CELL = CELL = ...`` ties the entries named, as :func:`categorical_gnn.tying.tie`
  does for a chain.
* ``CELL = ... = NUMERAL`` ties the entries named and fixes them to a value, as
  :func:`categorical_gnn.tying.fix_cells` does.
* ``point TENSOR`` asks every column of a probability tensor to be a point mass, as
  :func:`categorical_gnn.tying.deterministic` does.

A cell is a tensor name with zero-based indices, one per axis, in the axis order of the
shape: ``B[1,0,2]`` is next state 1, previous state 0, action 2. A numeral is an
optional minus sign, digits, optionally a point with more digits, and optionally an
exponent: ``0.5``, ``-2``, ``2.5e-1``. It must be a decimal that a double reads back
exactly, the condition under which the exporter writes a tensor entry. ``#`` starts a
comment. A line that starts with ``##`` is a heading in GNN and ends the section, so
:func:`categorical_gnn.gnn_io.tying_text` refuses a section that such a line cuts short.

A GNN file names no arithmetic, so :func:`parse` checks only the syntax and keeps each
numeral as written. :func:`apply` reads the numerals in the arithmetic of the theories
it is given, exactly as that arithmetic reads a tensor entry, and builds the theory.
:func:`render` writes the ties, fixes and point sequents of a theory back in a normal
form, so that ``apply(parse(render(theory)))`` has the same cell classes, the same fixed
values and the same point sequents as ``theory``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

from . import tying
from .arithmetic import OVERFLOW
from .generative import GenerativeTheories, Tensor
from .logic import Theory
from .structures import Element
from .tying import Cell, TyingError

SECTION = "Tying"
"""The heading of the section that carries the declarations."""

_NAME = r"[A-Za-z][A-Za-z0-9_]*"
_CELL = re.compile(rf"^({_NAME})\[\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*\]$")
_NUMERAL = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
_POINT = re.compile(rf"^point\s+({_NAME})$")


@dataclass(frozen=True)
class Declarations:
    """The content of a ``Tying`` section, before any arithmetic is chosen.

    ``ties`` holds one chain of cells per line that ties or fixes. ``fixes`` holds, for
    each line that ends in a numeral, the first cell of its chain and the numeral as
    written. ``points`` holds the tensors named by ``point`` lines.
    """

    ties: tuple[tuple[Cell, ...], ...] = ()
    fixes: tuple[tuple[Cell, str], ...] = ()
    points: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.ties or self.fixes or self.points)


class Content(NamedTuple):
    """What a ``Tying`` section can say about a theory, in a form that can be compared.

    ``classes`` lists every class of cells that is tied or fixed, with the element it is
    fixed to or ``None``. ``points`` lists the tensors with a point sequent.
    """

    classes: tuple[tuple[tuple[Cell, ...], Element | None], ...]
    points: tuple[str, ...]


def parse(text: str) -> Declarations:
    """Read the lines of a ``Tying`` section. Only the syntax is checked.

    A line that is none of the three kinds raises :class:`TyingError` with its number.
    Whether a tensor exists, an index is in range or a numeral is a value of the
    arithmetic is decided by :func:`apply`, which knows the shape and the arithmetic.
    """
    ties: list[tuple[Cell, ...]] = []
    fixes: list[tuple[Cell, str]] = []
    points: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        if point := _POINT.match(line):
            points.append(point[1])
            continue
        tokens = [token.strip() for token in line.split("=")]
        if len(tokens) < 2 or not all(tokens):
            raise TyingError(f"line {number} of the Tying section is not a declaration: {raw!r}")
        numeral = tokens.pop() if _NUMERAL.match(tokens[-1]) else None
        cells: list[Cell] = []
        for token in tokens:
            cell = _CELL.match(token)
            if cell is None:
                raise TyingError(
                    f"line {number} of the Tying section: {token!r} is neither a cell such "
                    "as B[0,1,0] nor, in last place, a numeral such as 0.5 or -2.5e-1"
                )
            cells.append((cell[1], tuple(int(index) for index in cell[2].split(","))))
        ties.append(tuple(cells))
        if numeral is not None:
            fixes.append((cells[0], numeral))
    return Declarations(tuple(ties), tuple(fixes), tuple(points))


def numeral_value(theories: GenerativeTheories, numeral: str) -> Element:
    """Read a decimal numeral in the arithmetic, as that arithmetic reads a tensor entry.

    A numeral the arithmetic cannot read raises :class:`TyingError`. So does a numeral
    that a modular arithmetic would reduce: over the integers modulo three, ``5`` is
    refused and not read as ``2``.
    """
    if not _NUMERAL.match(numeral):
        raise TyingError(f"{numeral!r} is not a decimal numeral")
    number = float(numeral)
    if number in (float("inf"), float("-inf")) or Fraction(numeral) != Fraction(repr(number)):
        raise TyingError(
            f"{numeral} is not a decimal that a double reads back exactly, so it would not "
            "be read as written"
        )
    try:
        value = theories.arithmetic.literal(number)
    except (ValueError, OverflowError) as error:
        raise TyingError(
            f"{numeral} is not a value of {theories.arithmetic.name}: {error}"
        ) from error
    if isinstance(value, int) and value != number:
        raise TyingError(f"{numeral} is not an element of {theories.arithmetic.name}")
    return value


def apply(
    theories: GenerativeTheories, declarations: Declarations, *, base: Theory | None = None
) -> Theory:
    """The theory ``base`` with the declared ties, fixes and point sequents added.

    ``base`` is the architecture theory by default. Cells are checked against the shape
    and numerals are read in the arithmetic of ``theories``. Declarations that fix one
    class of cells to two different values raise :class:`TyingError`.
    """
    theory = theories.architecture if base is None else base
    for chain in declarations.ties:
        theory = tying.tie(theory, theories, list(chain))
    for cell, numeral in declarations.fixes:
        theory = tying.fix_cells(theory, theories, {cell: numeral_value(theories, numeral)})
    for name in declarations.points:
        theory, _ = tying.deterministic(theories, name, base=theory)
    tying.cell_classes(theories, theory)
    return Theory(f"Tied({theory.name})", theory.signature, theory.sequents, theory.notes)


def model_theory(
    theories: GenerativeTheories, text: str | None, *, base: Theory | None = None
) -> Theory:
    """The theory a file's ``Tying`` section declares over ``base``.

    A file without the section declares nothing, and the result is ``base`` unchanged.
    """
    chosen = theories.architecture if base is None else base
    return chosen if text is None else apply(theories, parse(text), base=chosen)


def point_tensors(theory: Theory) -> tuple[str, ...]:
    """The tensors that a theory asks to have point-mass columns, in order, once each."""
    names = [s.name.partition(":")[2] for s in theory.sequents if s.name.startswith("point:")]
    return tuple(dict.fromkeys(names))


def content(theories: GenerativeTheories, theory: Theory) -> Content:
    """The tied and fixed classes of a theory and the tensors it asks to be point masses.

    Two theories with equal content differ at most in names, in the order of their
    sequents and in equations that follow from the others.
    """
    classes = tuple(
        (group.cells, tying.class_value(theories, group))
        for group in tying.cell_classes(theories, theory)
        if len(group.cells) > 1 or group.value is not None
    )
    return Content(classes, point_tensors(theory))


def _numeral(value: Element) -> str:
    from .gnn_export import ExportError, format_number

    if value == OVERFLOW:
        raise TyingError("the overflow element is not a number and cannot be written as a fix")
    try:
        return format_number(value)
    except (ExportError, ValueError, OverflowError) as error:
        raise TyingError(f"the fixed value {value!r} cannot be written: {error}") from error


def _cell(cell: Cell) -> str:
    return f"{cell[0]}[{','.join(str(index) for index in cell[1])}]"


def render(theories: GenerativeTheories, theory: Theory) -> str:
    """The ties, fixes and point sequents of a theory as the lines of a ``Tying`` section.

    One line per class of cells that is tied or fixed, cells in row-major order, then
    one ``point`` line per tensor. The text depends only on :func:`content`, so two
    theories with the same content give the same bytes. A theory with nothing to
    declare gives the empty string. A fixed value that has no decimal, such as one
    third, raises :class:`TyingError`.
    """
    lines = []
    for cells, value in content(theories, theory).classes:
        parts = [_cell(cell) for cell in cells]
        if value is not None:
            parts.append(_numeral(value))
        lines.append(" = ".join(parts))
    lines += [f"point {name}" for name in point_tensors(theory)]
    return "\n".join(lines)


def check(theories: GenerativeTheories, text: str) -> Declarations:
    """Parse a section and check it against a shape and an arithmetic. Returns the parse."""
    declarations = parse(text)
    apply(theories, declarations)
    return declarations


def satisfied(
    theories: GenerativeTheories, text: str | None, tensors: Mapping[str, Tensor]
) -> tuple[bool, list[str]]:
    """Whether a tensor set satisfies the ties, fixes and point sequents a file declares."""
    return tying.satisfied_by(theories, model_theory(theories, text), tensors)


__all__ = [
    "SECTION",
    "Content",
    "Declarations",
    "apply",
    "check",
    "content",
    "model_theory",
    "numeral_value",
    "parse",
    "point_tensors",
    "render",
    "satisfied",
]
