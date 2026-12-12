"""The finite stochastic layer of FEP_Formal, mirrored exactly in Python.

FEP_Formal (``fep_formal`` 2.1.0 at the pinned revision) defines finite probability
laws, normalized Markov kernels, a category of finite kernels with a predictive
functor, and a finite active-inference ``GenerativeModel``. This module re-implements
that layer with the same names and the same orientation conventions, using exact
``fractions.Fraction`` arithmetic wherever Lean's real-valued definitions are rational
expressions of their inputs.

Claim status. Nothing here rebuilds or checks Lean. The laws of the category and the
functor are *instance-checked*: the ``*_holds`` functions compare both sides on one
given instance, and the tests enumerate every kernel with entries in {0, 1/2, 1} over
small supports. That is a finite check, not a proof. The Lean statements themselves
are *lean-checked-upstream*; ``data/crosswalk.yaml`` records which declaration each
function here corresponds to.

Exactness. Laws, kernels, composition, prediction, joints, marginals and posteriors
are exact rationals. Entropy, cross entropy, KL divergence, surprisal, risk,
ambiguity, epistemic value and free energies involve logarithms and are returned as
Python floats. They follow Lean's totalized conventions: ``Real.log 0 = 0``, so a
zero-mass atom contributes nothing to an entropy or cross entropy, and ``finite_kl``
is the sum of ``q * klFun (p / q)`` with the term omitted where ``q = 0``.

Reading floats. A float in a tensor is read through its shortest decimal form, the
same reading as :func:`categorical_gnn.arithmetic.decimal_rationals`. A tensor whose
decimal reading is not exactly normalized is refused unless ``normalize=True`` is
passed, so ``0.33333`` three times is an error and not a silent rescaling.

Orientation. ``comp(later, earlier)`` applies ``earlier`` first, as Lean's
``FiniteKernel.comp later earlier`` does: ``comp(l, e).mass[x][z]`` is the sum over
``y`` of ``e.mass[x][y] * l.mass[y][z]``. In the category of finite kernels
(:class:`FinKernCat`) the composite ``f >> g`` is ``comp(g, f)``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, Literal

from .arithmetic import decimal_rationals
from .generative import OUTCOME, GenerativeTheories, shape_of
from .inversion import rational_posterior

type Label = Hashable
type Scalar = int | float | Fraction
type Tensor = Sequence[Any]

ZERO = Fraction(0)
ONE = Fraction(1)


class MarkovError(ValueError):
    """A law, kernel or model is malformed or a quantity is undefined."""


def decimal(value: Any) -> Fraction:
    """Read a number exactly: a float through its shortest decimal form."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise MarkovError(f"{value!r} is not a number")
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            raise MarkovError(f"{value!r} is not finite")
        return Fraction(repr(number))
    raise MarkovError(f"{value!r} is not a number")


def _check_support(support: Iterable[Label], what: str) -> tuple[Label, ...]:
    items = tuple(support)
    if not items:
        raise MarkovError(f"the {what} support is empty")
    if len(set(items)) != len(items):
        raise MarkovError(f"the {what} support repeats a label")
    return items


def _normalized(values: Sequence[Fraction], what: str, normalize: bool) -> tuple[Fraction, ...]:
    if any(v < 0 for v in values):
        raise MarkovError(f"{what} has a negative entry")
    total = sum(values, ZERO)
    if total == 1:
        return tuple(values)
    if normalize and total > 0:
        return tuple(v / total for v in values)
    raise MarkovError(f"{what} sums to {total}, not one")


def default_labels(prefix: str, count: int) -> tuple[str, ...]:
    """Labels ``prefix0, prefix1, ...``, the index names GNN models use."""
    return tuple(f"{prefix}{i}" for i in range(count))


@dataclass(frozen=True, eq=False)
class FiniteLaw:
    """A probability law on a finite support (Lean ``FEP.FiniteLaw``).

    ``mass`` maps every support label to a non-negative rational, and the masses sum
    to one. Construction validates both; entries may be given as ints, floats
    (decimal reading) or fractions.
    """

    support: tuple[Label, ...]
    mass: Mapping[Label, Fraction]

    def __post_init__(self) -> None:
        support = _check_support(self.support, "law")
        if set(self.mass) != set(support):
            raise MarkovError("the mass mapping and the support have different labels")
        values = _normalized([decimal(self.mass[x]) for x in support], "a law", False)
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "mass", MappingProxyType(dict(zip(support, values, strict=True))))

    def __call__(self, x: Label) -> Fraction:
        return self.mass[x]

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, FiniteLaw)
            and self.support == other.support
            and dict(self.mass) == dict(other.mass)
        )

    def __hash__(self) -> int:
        return hash((self.support, tuple(self.mass[x] for x in self.support)))

    @classmethod
    def from_tensor(
        cls,
        support: Iterable[Label],
        values: Sequence[Any],
        *,
        normalize: bool = False,
    ) -> FiniteLaw:
        """A law from a vector read through its decimal form.

        With ``normalize=False`` a vector whose reading does not sum to one raises.
        With ``normalize=True`` it is divided by its sum, which must be positive.
        """
        labels = _check_support(support, "law")
        if len(values) != len(labels):
            raise MarkovError(f"{len(values)} entries for a support of {len(labels)}")
        masses = _normalized([decimal(v) for v in values], "the vector", normalize)
        return cls(labels, dict(zip(labels, masses, strict=True)))

    @classmethod
    def point_mass(cls, support: Iterable[Label], chosen: Label) -> FiniteLaw:
        """The law concentrated at one label (Lean ``pointMass``)."""
        labels = _check_support(support, "law")
        if chosen not in labels:
            raise MarkovError(f"{chosen!r} is not in the support")
        return cls(labels, {x: ONE if x == chosen else ZERO for x in labels})

    @classmethod
    def uniform(cls, support: Iterable[Label]) -> FiniteLaw:
        """The uniform law (Lean ``uniform``)."""
        labels = _check_support(support, "law")
        return cls(labels, {x: Fraction(1, len(labels)) for x in labels})

    def product(self, other: FiniteLaw) -> FiniteLaw:
        """The independent product on pairs (Lean ``product``)."""
        pairs = tuple(product(self.support, other.support))
        return FiniteLaw(pairs, {(x, y): self.mass[x] * other.mass[y] for x, y in pairs})

    def _grid(self) -> tuple[tuple[Label, ...], tuple[Label, ...]]:
        pairs: tuple[Any, ...] = self.support
        if not all(isinstance(pair, tuple) and len(pair) == 2 for pair in pairs):
            raise MarkovError("the support is not a set of pairs")
        firsts = tuple(dict.fromkeys(pair[0] for pair in pairs))
        seconds = tuple(dict.fromkeys(pair[1] for pair in pairs))
        if len(firsts) * len(seconds) != len(self.support):
            raise MarkovError("the support is not a full product of two label sets")
        return firsts, seconds

    def fst_marginal(self) -> FiniteLaw:
        """First marginal of a law on pairs (Lean ``fstMarginal``)."""
        firsts, seconds = self._grid()
        return FiniteLaw(
            firsts, {x: sum((self.mass[(x, y)] for y in seconds), ZERO) for x in firsts}
        )

    def snd_marginal(self) -> FiniteLaw:
        """Second marginal of a law on pairs (Lean ``sndMarginal``)."""
        firsts, seconds = self._grid()
        return FiniteLaw(
            seconds, {y: sum((self.mass[(x, y)] for x in firsts), ZERO) for y in seconds}
        )

    def map(self, f: Callable[[Any], Label], target: Iterable[Label]) -> FiniteLaw:
        """Push the law through a function into ``target`` (Lean ``map``)."""
        labels = _check_support(target, "target")
        totals = dict.fromkeys(labels, ZERO)
        for x in self.support:
            image = f(x)
            if image not in totals:
                raise MarkovError(f"{x!r} is sent to {image!r}, outside the target support")
            totals[image] += self.mass[x]
        return FiniteLaw(labels, totals)


@dataclass(frozen=True, eq=False)
class FiniteKernel:
    """A normalized Markov kernel between finite supports (Lean ``FEP.FiniteKernel``).

    ``mass[x][y]`` is the probability of ``y`` given ``x``. Each row is a law on the
    target support.
    """

    source: tuple[Label, ...]
    target: tuple[Label, ...]
    mass: Mapping[Label, Mapping[Label, Fraction]]

    def __post_init__(self) -> None:
        source = _check_support(self.source, "source")
        target = _check_support(self.target, "target")
        if set(self.mass) != set(source):
            raise MarkovError("the kernel needs exactly one row for each source label")
        rows: dict[Label, Mapping[Label, Fraction]] = {}
        for x in source:
            row = self.mass[x]
            if set(row) != set(target):
                raise MarkovError(f"the row of {x!r} does not cover the target support")
            values = _normalized([decimal(row[y]) for y in target], f"the row of {x!r}", False)
            rows[x] = MappingProxyType(dict(zip(target, values, strict=True)))
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "mass", MappingProxyType(rows))

    def __call__(self, x: Label, y: Label) -> Fraction:
        return self.mass[x][y]

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, FiniteKernel)
            and self.source == other.source
            and self.target == other.target
            and all(dict(self.mass[x]) == dict(other.mass[x]) for x in self.source)
        )

    def __hash__(self) -> int:
        return hash((self.source, self.target, self.rows()))

    def rows(self) -> tuple[tuple[Fraction, ...], ...]:
        """The masses as a tuple of rows, in support order."""
        return tuple(tuple(self.mass[x][y] for y in self.target) for x in self.source)

    @classmethod
    def from_tensor(
        cls,
        source: Iterable[Label],
        target: Iterable[Label],
        rows: Sequence[Sequence[Any]],
        *,
        normalize: bool = False,
    ) -> FiniteKernel:
        """A kernel from ``rows[x][y]``, each entry read through its decimal form."""
        sources, targets = _check_support(source, "source"), _check_support(target, "target")
        if len(rows) != len(sources) or any(len(row) != len(targets) for row in rows):
            raise MarkovError(f"the rows must form a {len(sources)} by {len(targets)} table")
        mass = {
            x: dict(
                zip(
                    targets,
                    _normalized([decimal(v) for v in row], f"the row of {x!r}", normalize),
                    strict=True,
                )
            )
            for x, row in zip(sources, rows, strict=True)
        }
        return cls(sources, targets, mass)

    @classmethod
    def from_column_tensor(
        cls,
        source: Iterable[Label],
        target: Iterable[Label],
        columns: Sequence[Sequence[Any]],
        *,
        normalize: bool = False,
    ) -> FiniteKernel:
        """A kernel from ``columns[y][x]``, the GNN layout ``A[outcome][state]``.

        Each column, the entries for one source label, must be a law on the target.
        """
        sources, targets = _check_support(source, "source"), _check_support(target, "target")
        if len(columns) != len(targets) or any(len(col) != len(sources) for col in columns):
            raise MarkovError(f"the columns must form a {len(targets)} by {len(sources)} table")
        rows = [[columns[j][i] for j in range(len(targets))] for i in range(len(sources))]
        return cls.from_tensor(sources, targets, rows, normalize=normalize)

    def row(self, x: Label) -> FiniteLaw:
        """The output law for one input (Lean ``FiniteKernel.row``)."""
        return FiniteLaw(self.target, self.mass[x])

    @classmethod
    def identity(cls, support: Iterable[Label]) -> FiniteKernel:
        """The identity transition (Lean ``identity``)."""
        return identity(support)

    @classmethod
    def deterministic(
        cls, source: Iterable[Label], target: Iterable[Label], f: Callable[[Any], Label]
    ) -> FiniteKernel:
        """The deterministic kernel of a function (Lean ``deterministic``)."""
        return deterministic(source, target, f)

    def comp(self, earlier: FiniteKernel) -> FiniteKernel:
        """``self`` after ``earlier``: Lean ``FiniteKernel.comp self earlier``."""
        return comp(self, earlier)

    def predictive(self, prior: FiniteLaw) -> FiniteLaw:
        """The predictive law of ``prior`` pushed through this kernel."""
        return predictive(prior, self)

    def joint(self, prior: FiniteLaw) -> FiniteLaw:
        """The joint law of ``prior`` and this kernel."""
        return joint(prior, self)

    def posterior(self, prior: FiniteLaw, y: Label) -> FiniteLaw:
        """The Bayes posterior at evidence ``y``."""
        return posterior(prior, self, y)


def identity(support: Iterable[Label]) -> FiniteKernel:
    """The identity transition on a support (Lean ``FiniteKernel.identity``)."""
    labels = _check_support(support, "identity")
    return deterministic(labels, labels, lambda x: x)


def deterministic(
    source: Iterable[Label], target: Iterable[Label], f: Callable[[Any], Label]
) -> FiniteKernel:
    """The kernel that sends ``x`` to ``f(x)`` with probability one."""
    sources, targets = _check_support(source, "source"), _check_support(target, "target")
    mass: dict[Label, dict[Label, Fraction]] = {}
    for x in sources:
        image = f(x)
        if image not in targets:
            raise MarkovError(f"{x!r} is sent to {image!r}, outside the target support")
        mass[x] = {y: ONE if y == image else ZERO for y in targets}
    return FiniteKernel(sources, targets, mass)


def comp(later: FiniteKernel, earlier: FiniteKernel) -> FiniteKernel:
    """Sequential composition (Lean ``FiniteKernel.comp later earlier``).

    ``earlier`` runs first: the mass from ``x`` to ``z`` is the sum over ``y`` of
    ``earlier.mass[x][y] * later.mass[y][z]``.
    """
    if earlier.target != later.source:
        raise MarkovError("the target of the earlier kernel is not the source of the later one")
    mass = {
        x: {
            z: sum((earlier.mass[x][y] * later.mass[y][z] for y in earlier.target), ZERO)
            for z in later.target
        }
        for x in earlier.source
    }
    return FiniteKernel(earlier.source, later.target, mass)


def joint(prior: FiniteLaw, kernel: FiniteKernel) -> FiniteLaw:
    """The joint law on pairs ``(x, y)`` with mass ``prior(x) * kernel(x, y)``."""
    _require_prior(prior, kernel)
    pairs = tuple(product(prior.support, kernel.target))
    return FiniteLaw(pairs, {(x, y): prior.mass[x] * kernel.mass[x][y] for x, y in pairs})


def predictive(prior: FiniteLaw, kernel: FiniteKernel) -> FiniteLaw:
    """The second marginal of the joint: ``y`` gets the sum of ``prior(x) * kernel(x, y)``."""
    return joint(prior, kernel).snd_marginal()


def posterior(prior: FiniteLaw, kernel: FiniteKernel, y: Label) -> FiniteLaw:
    """The exact Bayes posterior over sources given the evidence ``y``.

    Lean takes a proof that the predictive mass of ``y`` is positive. Here that
    hypothesis is checked and a :class:`MarkovError` is raised when it fails.
    """
    evidence = predictive(prior, kernel)
    if y not in evidence.mass:
        raise MarkovError(f"{y!r} is not in the target support")
    if evidence.mass[y] <= 0:
        raise MarkovError(f"the predictive mass of {y!r} is zero, so the posterior is undefined")
    return FiniteLaw(
        prior.support,
        {x: prior.mass[x] * kernel.mass[x][y] / evidence.mass[y] for x in prior.support},
    )


def _require_prior(prior: FiniteLaw, kernel: FiniteKernel) -> None:
    if prior.support != kernel.source:
        raise MarkovError("the prior support is not the kernel source")


def _require_same_support(p: FiniteLaw, q: FiniteLaw) -> None:
    if p.support != q.support:
        raise MarkovError("the two laws have different supports")


# --- instance checks of the Lean theorems ------------------------------------------------


def comp_assoc_holds(latest: FiniteKernel, middle: FiniteKernel, earliest: FiniteKernel) -> bool:
    """Instance check of ``comp_assoc`` on three composable kernels."""
    return comp(latest, comp(middle, earliest)) == comp(comp(latest, middle), earliest)


def comp_identity_right_holds(kernel: FiniteKernel) -> bool:
    """Instance check of ``comp_identity_right``: identity before the kernel."""
    return comp(kernel, identity(kernel.source)) == kernel


def comp_identity_left_holds(kernel: FiniteKernel) -> bool:
    """Instance check of ``comp_identity_left``: identity after the kernel."""
    return comp(identity(kernel.target), kernel) == kernel


def predictive_identity_holds(prior: FiniteLaw) -> bool:
    """Instance check of ``predictive_identity`` on one prior."""
    return predictive(prior, identity(prior.support)) == prior


def predictive_comp_holds(prior: FiniteLaw, later: FiniteKernel, earlier: FiniteKernel) -> bool:
    """Instance check of ``predictive_comp``: prediction commutes with composition."""
    return predictive(prior, comp(later, earlier)) == predictive(predictive(prior, earlier), later)


def posterior_mul_predictive_holds(prior: FiniteLaw, kernel: FiniteKernel, y: Label) -> bool:
    """Instance check of ``posterior_mul_predictive`` at one evidence value."""
    post = posterior(prior, kernel, y)
    evidence = predictive(prior, kernel).mass[y]
    return all(post.mass[x] * evidence == prior.mass[x] * kernel.mass[x][y] for x in prior.support)


def bayes_consistent(prior: FiniteLaw, kernel: FiniteKernel) -> bool:
    """Whether the joint equals evidence times posterior at every outcome.

    At an outcome with zero predictive mass the posterior is undefined, and the joint
    must then vanish there; this is the content of Bayes' rule on the whole support.
    """
    law = joint(prior, kernel)
    evidence = predictive(prior, kernel)

    def at(y: Label) -> bool:
        if evidence.mass[y] == 0:
            return all(law.mass[(x, y)] == 0 for x in prior.support)
        post = posterior(prior, kernel, y)
        return all(law.mass[(x, y)] == evidence.mass[y] * post.mass[x] for x in prior.support)

    return all(at(y) for y in kernel.target)


def joint_fst_marginal_holds(prior: FiniteLaw, kernel: FiniteKernel) -> bool:
    """Instance check of ``joint_fstMarginal_mass``: the joint reconstructs its prior."""
    return joint(prior, kernel).fst_marginal() == prior


def product_marginals_hold(p: FiniteLaw, q: FiniteLaw) -> bool:
    """Instance check of ``product_fstMarginal`` and ``product_sndMarginal``."""
    both = p.product(q)
    return both.fst_marginal() == p and both.snd_marginal() == q


def map_comp_holds(
    p: FiniteLaw,
    f: Callable[[Any], Label],
    middle: Iterable[Label],
    g: Callable[[Any], Label],
    target: Iterable[Label],
) -> bool:
    """Instance check of ``FiniteLaw.map_comp``: two pushforwards are the composite's."""
    middle_support = tuple(middle)
    return p.map(f, middle_support).map(g, target) == p.map(lambda x: g(f(x)), target)


# --- the category of finite kernels and the predictive functor ---------------------------


@dataclass(frozen=True)
class FinKernCat:
    """An object of the category of finite kernels (Lean ``FinKernCat``).

    A morphism ``X -> Y`` is a :class:`FiniteKernel` with ``source == X.support`` and
    ``target == Y.support``.
    """

    support: tuple[Label, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "support", _check_support(self.support, "object"))

    def hom_contains(self, other: FinKernCat, kernel: FiniteKernel) -> bool:
        """Whether ``kernel`` is a morphism from this object to ``other``."""
        return kernel.source == self.support and kernel.target == other.support


def category_identity(x: FinKernCat) -> FiniteKernel:
    """The identity morphism of an object (Lean ``finiteKernelCategory`` field ``id``)."""
    return identity(x.support)


def category_comp(f: FiniteKernel, g: FiniteKernel) -> FiniteKernel:
    """Diagrammatic composite ``f >> g``: first ``f``, then ``g``, which is ``comp(g, f)``."""
    return comp(g, f)


@dataclass(frozen=True)
class PredictiveFunctor:
    """The predictive functor from finite kernels to sets (Lean ``predictiveFunctor``).

    On objects it sends ``X`` to the set of laws on ``X.support``, and on a morphism it
    sends a kernel to the map ``prior -> predictive(prior, kernel)``. Sets of laws are
    infinite, so the object part is a membership test.
    """

    def contains(self, x: FinKernCat, law: FiniteLaw) -> bool:
        """Whether ``law`` is an element of the image of the object ``x``."""
        return law.support == x.support

    def map(self, kernel: FiniteKernel) -> Callable[[FiniteLaw], FiniteLaw]:
        """The function a kernel induces on laws."""
        return lambda prior: predictive(prior, kernel)

    def preserves_identity(self, x: FinKernCat, law: FiniteLaw) -> bool:
        """Instance check of ``map_id`` at one law."""
        return self.map(category_identity(x))(law) == law

    def preserves_composition(self, f: FiniteKernel, g: FiniteKernel, law: FiniteLaw) -> bool:
        """Instance check of ``map_comp`` at one law: ``F(f >> g) = F(g) after F(f)``."""
        return self.map(category_comp(f, g))(law) == self.map(g)(self.map(f)(law))


def category_laws_hold(f: FiniteKernel, g: FiniteKernel, h: FiniteKernel) -> bool:
    """Identity and associativity in :class:`FinKernCat` for three composable morphisms."""
    left = FinKernCat(f.source)
    right = FinKernCat(f.target)
    return (
        category_comp(category_identity(left), f) == f
        and category_comp(f, category_identity(right)) == f
        and category_comp(category_comp(f, g), h) == category_comp(f, category_comp(g, h))
    )


# --- enumeration for exhaustive instance checks ------------------------------------------


def all_laws(support: Iterable[Label], values: Sequence[Scalar]) -> Iterator[FiniteLaw]:
    """Every law on ``support`` whose masses all lie in ``values``."""
    labels = _check_support(support, "law")
    grid = tuple(dict.fromkeys(decimal(v) for v in values))
    for masses in product(grid, repeat=len(labels)):
        if sum(masses, ZERO) == 1:
            yield FiniteLaw(labels, dict(zip(labels, masses, strict=True)))


def all_kernels(
    source: Iterable[Label], target: Iterable[Label], values: Sequence[Scalar]
) -> Iterator[FiniteKernel]:
    """Every kernel from ``source`` to ``target`` whose entries all lie in ``values``."""
    sources, targets = _check_support(source, "source"), _check_support(target, "target")
    rows = [tuple(law.mass[y] for y in targets) for law in all_laws(targets, values)]
    for chosen in product(rows, repeat=len(sources)):
        yield FiniteKernel(
            sources,
            targets,
            {
                x: dict(zip(targets, row, strict=True))
                for x, row in zip(sources, chosen, strict=True)
            },
        )


# --- information quantities, with Lean's totalized conventions ---------------------------


def _log(x: Fraction) -> float:
    """Natural logarithm with ``log 0 = 0``, as Lean's ``Real.log``."""
    if x <= 0:
        return 0.0
    return math.log(x.numerator) - math.log(x.denominator)


def kl_fun(x: Fraction) -> float:
    """Mathlib's ``klFun``: ``x log x - x + 1``, clamped at zero against rounding."""
    if x == 1:
        return 0.0
    value = float(x)
    return max(0.0, value * _log(x) - value + 1.0)


def entropy(p: FiniteLaw) -> float:
    """Shannon entropy in nats with ``0 log 0 = 0`` (Lean ``entropy``)."""
    return math.fsum(-float(m) * _log(m) for m in p.mass.values())


def cross_entropy(p: FiniteLaw, q: FiniteLaw) -> float:
    """``sum -p(x) log q(x)`` with ``log 0 = 0`` (Lean ``crossEntropy``)."""
    _require_same_support(p, q)
    return math.fsum(-float(p.mass[x]) * _log(q.mass[x]) for x in p.support)


def _weighted_kl(p: Fraction, q: Fraction) -> Fraction:
    ratio = p / q
    delta = ratio - 1
    if abs(delta) <= Fraction(1, 10_000):
        # Expand klFun(1 + delta) through degree five to avoid cancellation.
        # At this cutoff, the first omitted term changes the result by less than
        # double precision. Apply the reference mass before rounding to float.
        d = float(delta)
        coefficient = 0.5 + d * (-1 / 6 + d * (1 / 12 - d / 20))
        return q * delta**2 * Fraction(coefficient)

    # Expand q * klFun(p / q) before converting to float. The individual ratio
    # may overflow and the reference mass may underflow even for a finite result.
    log_ratio = math.log1p(float(delta)) if Fraction(-1, 2) <= delta <= 1 else _log(ratio)
    return max(ZERO, p * Fraction(log_ratio) + q - p)


def finite_kl(p: FiniteLaw, q: FiniteLaw) -> float:
    """``sum q(x) klFun(p(x) / q(x))`` with zero-reference atoms contributing nothing.

    Where ``p`` is absolutely continuous with respect to ``q`` this is the usual
    ``KL(p || q)``. Where ``p`` puts mass outside the support of ``q`` it adds that
    mass instead of diverging, as Lean's totalized ``finiteKL`` does.
    """
    _require_same_support(p, q)
    terms = [_weighted_kl(p.mass[x], q.mass[x]) for x in p.support if q.mass[x] > 0]
    total = math.fsum(map(float, terms))
    if total <= sys.float_info.min:
        # Several contributions can round to zero or lose precision as floats
        # even when their sum is representable. Round the aggregate once here.
        return float(sum(terms, ZERO))
    return total


def conditional_entropy(prior: FiniteLaw, kernel: FiniteKernel) -> float:
    """``sum prior(x) * entropy(row x)`` (Lean ``conditionalEntropy``)."""
    _require_prior(prior, kernel)
    return math.fsum(float(prior.mass[x]) * entropy(kernel.row(x)) for x in prior.support)


def mutual_information(law: FiniteLaw) -> float:
    """KL from a joint law to the product of its marginals (Lean ``mutualInformation``)."""
    return finite_kl(law, law.fst_marginal().product(law.snd_marginal()))


# --- the active-inference generative model -----------------------------------------------


@dataclass(frozen=True)
class GenerativeModel:
    """A finite policy-conditioned generative model (Lean ``ActiveInference.GenerativeModel``).

    The fields are Lean's, in order: ``initial_state`` (GNN ``D``), ``transition``
    (``B``, one kernel on states for each policy), ``likelihood`` (``A``, a kernel from
    states to outcomes), ``preferences`` (``C``, a *law* on outcomes) and
    ``policy_prior`` (``E``). The policies are the support of ``policy_prior``.
    """

    initial_state: FiniteLaw
    transition: Mapping[Label, FiniteKernel]
    likelihood: FiniteKernel
    preferences: FiniteLaw
    policy_prior: FiniteLaw

    def __post_init__(self) -> None:
        states = self.initial_state.support
        if set(self.transition) != set(self.policy_prior.support):
            raise MarkovError("the transitions and the policy prior need the same policies")
        for policy, kernel in self.transition.items():
            if kernel.source != states or kernel.target != states:
                raise MarkovError(f"the transition of {policy!r} is not a kernel on the states")
        if self.likelihood.source != states:
            raise MarkovError("the likelihood source is not the state support")
        if self.likelihood.target != self.preferences.support:
            raise MarkovError("the preference support is not the likelihood target")
        object.__setattr__(self, "transition", MappingProxyType(dict(self.transition)))

    @property
    def states(self) -> tuple[Label, ...]:
        """The state support."""
        return self.initial_state.support

    @property
    def outcomes(self) -> tuple[Label, ...]:
        """The outcome support."""
        return self.preferences.support

    @property
    def policies(self) -> tuple[Label, ...]:
        """The policy support."""
        return self.policy_prior.support

    @classmethod
    def from_tensors(
        cls,
        *,
        A: Tensor,
        B: Tensor,
        D: Tensor,
        C: Tensor | None = None,
        E: Tensor | None = None,
        preferences: Literal["law", "log"] = "law",
        normalize: bool = False,
        states: Sequence[Label] | None = None,
        outcomes: Sequence[Label] | None = None,
        policies: Sequence[Label] | None = None,
    ) -> GenerativeModel:
        """Read GNN tensors under the denotation's conventions.

        ``A[outcome][state]``, ``B[next][previous][action]`` (or ``B[next][previous]``
        for a model with one policy), ``D[state]``, ``C[outcome]`` and ``E[action]``.
        Every entry is read through its decimal form and every ``A`` column, ``B``
        column and the vectors ``D`` and ``E`` must be exactly normalized unless
        ``normalize=True``.

        ``preferences="law"`` reads ``C`` as a probability vector, as Lean does.
        ``preferences="log"`` reads it as log-preferences and takes the softmax of the
        floats ``exp(c)``; the result is an exact rational law, but it is computed
        from floats. A missing ``C`` or ``E`` becomes the uniform law, a convention of
        this reader and not a statement about the GNN file.
        """
        n_out, n_state = _dims2(A, "A")
        s_labels = _labels(states, "s", n_state, "states")
        o_labels = _labels(outcomes, "o", n_out, "outcomes")
        three_axes = _depth(B) == 3
        n_next, n_prev = _dims2(B, "B")
        if n_next != n_state or n_prev != n_state:
            raise MarkovError("B must be states by states by policies")
        n_policy = len(B[0][0]) if three_axes else 1
        _require_rectangular(B, (n_state, n_state, n_policy) if three_axes else (n_state, n_state))
        p_labels = _labels(policies, "u", n_policy, "policies")
        transition: dict[Label, FiniteKernel] = {}
        for k, policy in enumerate(p_labels):
            columns = [
                [B[nxt][prev][k] if three_axes else B[nxt][prev] for prev in range(n_state)]
                for nxt in range(n_state)
            ]
            transition[policy] = FiniteKernel.from_column_tensor(
                s_labels, s_labels, columns, normalize=normalize
            )
        if C is None:
            preference_law = FiniteLaw.uniform(o_labels)
        elif preferences == "law":
            preference_law = FiniteLaw.from_tensor(o_labels, C, normalize=normalize)
        else:
            preference_law = _softmax(o_labels, C)
        policy_prior = (
            FiniteLaw.uniform(p_labels)
            if E is None
            else FiniteLaw.from_tensor(p_labels, E, normalize=normalize)
        )
        return cls(
            FiniteLaw.from_tensor(s_labels, D, normalize=normalize),
            transition,
            FiniteKernel.from_column_tensor(s_labels, o_labels, A, normalize=normalize),
            preference_law,
            policy_prior,
        )


def _depth(tensor: Tensor) -> int:
    depth, level = 0, tensor
    while isinstance(level, (list, tuple)):
        depth += 1
        if not level:
            break
        level = level[0]
    return depth


def _require_rectangular(tensor: Tensor, dims: tuple[int, ...]) -> None:
    """Refuse a ragged ``B`` before any index is read from it."""

    def walk(level: Any, depth: int) -> bool:
        if not isinstance(level, (list, tuple)) or len(level) != dims[depth]:
            return False
        return depth == len(dims) - 1 or all(walk(item, depth + 1) for item in level)

    if not walk(tensor, 0):
        raise MarkovError(f"B must be a rectangular table of shape {dims}")


def _dims2(tensor: Tensor, name: str) -> tuple[int, int]:
    if _depth(tensor) < 2 or not tensor or not tensor[0]:
        raise MarkovError(f"{name} must have at least two axes")
    return len(tensor), len(tensor[0])


def _labels(given: Sequence[Label] | None, prefix: str, count: int, what: str) -> tuple[Label, ...]:
    if given is None:
        return default_labels(prefix, count)
    if len(given) != count:
        raise MarkovError(f"{len(given)} {what} labels for {count} {what}")
    return tuple(given)


def _softmax(support: Sequence[Label], logs: Sequence[Any]) -> FiniteLaw:
    if len(logs) != len(support):
        raise MarkovError(f"{len(logs)} log-preferences for {len(support)} outcomes")
    weights = [Fraction(math.exp(float(decimal(c)))) for c in logs]
    total = sum(weights, ZERO)
    labels = tuple(support)
    return FiniteLaw(labels, {x: w / total for x, w in zip(labels, weights, strict=True)})


def predicted_state(model: GenerativeModel, policy: Label) -> FiniteLaw:
    """State prediction under one policy (Lean ``predictedState``)."""
    return model.transition[policy].predictive(model.initial_state)


def predicted_joint(model: GenerativeModel, policy: Label) -> FiniteLaw:
    """Predicted state-outcome joint under a policy (Lean ``predictedJoint``)."""
    return model.likelihood.joint(predicted_state(model, policy))


def predicted_outcome(model: GenerativeModel, policy: Label) -> FiniteLaw:
    """Predicted outcome law under a policy (Lean ``predictedOutcome``)."""
    return model.likelihood.predictive(predicted_state(model, policy))


def rollout_kernel(model: GenerativeModel, plan: Sequence[Label]) -> FiniteKernel:
    """Open-loop rollout of a plan; the first policy acts first (Lean ``rolloutKernel``)."""
    kernel = identity(model.states)
    for policy in plan:
        kernel = comp(model.transition[policy], kernel)
    return kernel


def planned_state(model: GenerativeModel, plan: Sequence[Label]) -> FiniteLaw:
    """State prediction after an open-loop plan (Lean ``plannedState``)."""
    return rollout_kernel(model, plan).predictive(model.initial_state)


def planned_outcome(model: GenerativeModel, plan: Sequence[Label]) -> FiniteLaw:
    """Outcome prediction after an open-loop plan (Lean ``plannedOutcome``)."""
    return model.likelihood.predictive(planned_state(model, plan))


def posterior_state(model: GenerativeModel, policy: Label, outcome: Label) -> FiniteLaw:
    """Exact state posterior at an outcome of positive predicted mass (Lean ``posteriorState``)."""
    return model.likelihood.posterior(predicted_state(model, policy), outcome)


def full_support(model: GenerativeModel) -> bool:
    """Lean's ``FullSupport`` contract for every policy.

    Predicted states and predicted outcomes have positive mass everywhere, and so do
    the preferences.
    """
    return all(m > 0 for m in model.preferences.mass.values()) and all(
        all(m > 0 for m in predicted_state(model, policy).mass.values())
        and all(m > 0 for m in predicted_outcome(model, policy).mass.values())
        for policy in model.policies
    )


def outcome_surprisal(model: GenerativeModel, policy: Label, outcome: Label) -> float:
    """``-log`` of the predicted outcome mass (Lean ``outcomeSurprisal``, totalized at zero)."""
    return -_log(predicted_outcome(model, policy).mass[outcome])


def risk(model: GenerativeModel, policy: Label) -> float:
    """KL from predicted outcomes to preferred outcomes (Lean ``risk``)."""
    return finite_kl(predicted_outcome(model, policy), model.preferences)


def ambiguity(model: GenerativeModel, policy: Label) -> float:
    """Likelihood entropy averaged over predicted states (Lean ``ambiguity``)."""
    return conditional_entropy(predicted_state(model, policy), model.likelihood)


def epistemic_value(model: GenerativeModel, policy: Label) -> float:
    """Mutual information of the predicted state-outcome joint (Lean ``epistemicValue``)."""
    return mutual_information(predicted_joint(model, policy))


def pragmatic_cost(model: GenerativeModel, policy: Label) -> float:
    """Cross entropy of predicted outcomes against preferences (Lean ``pragmaticCost``)."""
    return cross_entropy(predicted_outcome(model, policy), model.preferences)


def expected_free_energy(model: GenerativeModel, policy: Label) -> float:
    """``pragmatic_cost - epistemic_value`` (Lean ``expectedFreeEnergy``).

    The identity ``risk + ambiguity`` is a Lean theorem under ``FullSupport`` and is
    instance-checked here, not assumed: see :func:`efe_decomposition_residual`.
    """
    return pragmatic_cost(model, policy) - epistemic_value(model, policy)


def efe_decomposition_residual(model: GenerativeModel, policy: Label) -> float:
    """``expected_free_energy - (risk + ambiguity)``; zero up to rounding under full support."""
    return expected_free_energy(model, policy) - (risk(model, policy) + ambiguity(model, policy))


def variational_free_energy(
    model: GenerativeModel, policy: Label, outcome: Label, recognition: FiniteLaw
) -> float:
    """``KL(Q || posterior) + surprisal`` (Lean ``variationalFreeEnergy``).

    Raises :class:`MarkovError` when the outcome has zero predicted mass, the
    hypothesis Lean carries as a proof argument.
    """
    post = posterior_state(model, policy, outcome)
    return finite_kl(recognition, post) + outcome_surprisal(model, policy, outcome)


# --- agreement with the evaluation reduct ------------------------------------------------


def evaluation_reduct_law(tensors: Mapping[str, Tensor]) -> FiniteLaw:
    """The outcome law that the coherent-theory evaluation reduct computes from ``A`` and ``D``.

    The tensors are read through :func:`decimal_rationals`, the shape is inferred as in
    :mod:`categorical_gnn.generative`, and the reduct of the fixed model along the
    evaluation interpretation gives ``p(o) = sum_s A(o, s) D(s)``.
    """
    subset = {name: tensors[name] for name in ("A", "D")}
    theories = GenerativeTheories(shape_of(subset), decimal_rationals())
    reduct = theories.evaluation.reduct(theories.model(subset))
    labels = theories.shape.indices(OUTCOME)
    return FiniteLaw(labels, {o: decimal(reduct.apply("p", (o,))) for o in labels})


def evaluation_agrees(tensors: Mapping[str, Tensor]) -> bool:
    """Whether the evaluation reduct equals ``predictive(D, A-kernel)`` exactly.

    ``D`` must be a law and every column of ``A`` must be a law over the decimal
    reading; otherwise :class:`MarkovError` is raised before any comparison.
    """
    a, d = tensors["A"], tensors["D"]
    n_out, n_state = _dims2(a, "A")
    states, outcomes = default_labels("s", n_state), default_labels("o", n_out)
    prior = FiniteLaw.from_tensor(states, d)
    kernel = FiniteKernel.from_column_tensor(states, outcomes, a)
    return evaluation_reduct_law(tensors) == predictive(prior, kernel)


def posterior_agrees(tensors: Mapping[str, Tensor], outcome: int) -> bool:
    """Whether the posterior relation's unique value equals ``posterior(D, A-kernel, o)``.

    ``inversion.rational_posterior`` is the relation of ``lean/CategoricalGnn/Inversion.lean``,
    stated by division over the exact rationals and single-valued at a non-zero evidence
    (``lean/CategoricalGnn/InversionBridge.lean`` relates it to FEP_Formal's bundled
    ``FEP.FiniteKernel.posterior`` at the overlap). This compares its posterior dictionary
    with this module's Lean-mirrored :func:`posterior`, built from the same ``A`` and ``D``
    tensors, on one outcome. Raises :class:`MarkovError` when the evidence at ``outcome`` is
    zero, matching :func:`posterior`'s own hypothesis failure.
    """
    a, d = tensors["A"], tensors["D"]
    n_out, n_state = _dims2(a, "A")
    states, outcomes = default_labels("s", n_state), default_labels("o", n_out)
    subset = {"A": a, "D": d}
    theories = GenerativeTheories(shape_of(subset), decimal_rationals())
    result = rational_posterior(theories, subset, outcome)
    if not result["defined"]:
        raise MarkovError(
            f"the evidence at outcome {outcome} is zero, so the posterior is undefined"
        )
    relation_law = FiniteLaw(states, result["posterior"])
    prior = FiniteLaw.from_tensor(states, d)
    kernel = FiniteKernel.from_column_tensor(states, outcomes, a)
    return relation_law == posterior(prior, kernel, outcomes[outcome])
