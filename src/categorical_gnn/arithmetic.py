"""Number systems as structures: the values a generative model's tensors take.

The paper works over floating point numbers because they form a finite set with total
operations, so their arithmetic can be hard coded into a coherent theory (Lemma 4.1 of
arXiv:2604.15100). Three kinds of arithmetic are provided.

``float64`` is that choice: finite in principle, far too large to list, so its carrier
is intensional and its hard-coding axioms are counted and never written out.
``decimal_rationals`` reads each authored decimal literal as an exact rational. The
rationals are countably infinite, so hard coding them needs countable disjunctions and
the resulting theory is geometric, not coherent (Corollary 3.8). ``grid`` and
``modular`` are small finite arithmetics whose hard coding is written out in full, for
tests that enumerate every model.

Each arithmetic interprets one signature: addition, multiplication, zero and one, a
predicate ``nonneg`` and a predicate ``unit`` that holds of the values accepted as a
total probability of one.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .logic import Operation, Predicate, Signature
from .structures import Carrier, Element, Intensional, Structure

R = "R"

ARITHMETIC = Signature(
    (R,),
    (
        Operation("add", (R, R), R),
        Operation("mul", (R, R), R),
        Operation("zero", (), R),
        Operation("one", (), R),
    ),
    (Predicate("nonneg", (R,)), Predicate("unit", (R,))),
)

OVERFLOW = "overflow"


@dataclass(frozen=True)
class Arithmetic:
    """A number system with the operations and predicates of :data:`ARITHMETIC`."""

    name: str
    carrier: Carrier
    add: Callable[[Any, Any], Element]
    mul: Callable[[Any, Any], Element]
    zero: Element
    one: Element
    nonneg: Callable[[Any], bool]
    unit: Callable[[Any], bool]
    literal: Callable[[float], Element]
    logic: str
    cardinality: str

    @property
    def finite(self) -> bool:
        """Whether the carrier is listed, so that its hard coding can be written out."""
        return not isinstance(self.carrier, Intensional)

    def structure(self) -> Structure:
        """This arithmetic as a structure for :data:`ARITHMETIC`."""
        return Structure(
            ARITHMETIC,
            {R: self.carrier},
            {
                "add": lambda args: self.add(*args),
                "mul": lambda args: self.mul(*args),
                "zero": lambda _args: self.zero,
                "one": lambda _args: self.one,
            },
            {"nonneg": lambda args: self.nonneg(*args), "unit": lambda args: self.unit(*args)},
        )


def _finite_float(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value!r} is not a finite number")
    return number


def float64(atol: float = 0.0) -> Arithmetic:
    """IEEE 754 binary64 with Python's rounding. ``unit`` accepts ``|x - 1| <= atol``.

    With ``atol=0`` the test is exact equality with one. Equality of elements is
    numeric equality, so the two signed zeros are one element, and the values that
    are not numbers are excluded: a literal must be finite.
    """
    if not (math.isfinite(atol) and atol >= 0):
        raise ValueError("the tolerance must be finite and non-negative")
    return Arithmetic(
        name="float64" if atol == 0 else f"float64(atol={atol!r})",
        carrier=Intensional("float64", lambda x: isinstance(x, float)),
        add=lambda a, b: a + b,
        mul=lambda a, b: a * b,
        zero=0.0,
        one=1.0,
        nonneg=lambda a: a >= 0.0,
        unit=lambda a: abs(a - 1.0) <= atol,
        literal=_finite_float,
        logic="coherent",
        cardinality="finite (fewer than 2**64 values)",
    )


def decimal_rationals() -> Arithmetic:
    """Exact rationals. A float literal is read through its shortest decimal form."""
    return Arithmetic(
        name="decimal rationals",
        carrier=Intensional("Q", lambda x: isinstance(x, Fraction)),
        add=lambda a, b: a + b,
        mul=lambda a, b: a * b,
        zero=Fraction(0),
        one=Fraction(1),
        nonneg=lambda a: a >= 0,
        unit=lambda a: a == 1,
        literal=lambda x: Fraction(repr(float(x))),
        logic="geometric",
        cardinality="countably infinite",
    )


def grid(denominator: int) -> Arithmetic:
    """Probabilities ``k/denominator`` in the unit interval, with one overflow element.

    A sum above one, or a product that leaves the grid, is the overflow element, which
    absorbs both operations. This keeps the operations total on a finite carrier.
    """
    if denominator < 1:
        raise ValueError("the denominator must be positive")
    points = tuple(Fraction(k, denominator) for k in range(denominator + 1))
    on_grid = set(points)

    def lift(operation: Callable[[Fraction, Fraction], Fraction]) -> Callable[[Any, Any], Element]:
        def total(a: Any, b: Any) -> Element:
            if a == OVERFLOW or b == OVERFLOW:
                return OVERFLOW
            value = operation(a, b)
            return value if value in on_grid else OVERFLOW

        return total

    def literal(x: float) -> Element:
        value = Fraction(repr(float(x)))
        if value not in on_grid:
            raise ValueError(f"{x!r} is not a multiple of 1/{denominator} in the unit interval")
        return value

    return Arithmetic(
        name=f"grid(1/{denominator})",
        carrier=(*points, OVERFLOW),
        add=lift(lambda a, b: a + b),
        mul=lift(lambda a, b: a * b),
        zero=Fraction(0),
        one=Fraction(1),
        nonneg=lambda a: a != OVERFLOW,
        unit=lambda a: a == 1,
        literal=literal,
        logic="coherent",
        cardinality=str(denominator + 2),
    )


def modular(modulus: int) -> Arithmetic:
    """The ring of integers modulo ``modulus``. Every element counts as non-negative."""
    if modulus < 2:
        raise ValueError("the modulus must be at least two")

    def literal(x: float) -> Element:
        if x != int(x):
            raise ValueError(f"{x!r} is not an integer")
        return int(x) % modulus

    return Arithmetic(
        name=f"Z/{modulus}",
        carrier=tuple(range(modulus)),
        add=lambda a, b: (a + b) % modulus,
        mul=lambda a, b: (a * b) % modulus,
        zero=0,
        one=1 % modulus,
        nonneg=lambda _a: True,
        unit=lambda a: a == 1 % modulus,
        literal=literal,
        logic="coherent",
        cardinality=str(modulus),
    )
