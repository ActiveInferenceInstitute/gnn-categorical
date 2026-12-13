"""Instance checks for directional Fisher information through fixed finite kernels."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .markov import ZERO, FiniteKernel, FiniteLaw, Label, MarkovError


@dataclass(frozen=True)
class _Tangent:
    law: FiniteLaw
    direction: dict[Label, Fraction]

    def __post_init__(self) -> None:
        if sum(self.direction.values(), ZERO) != 0:
            raise MarkovError("prior direction must sum to zero")
        if any(self.direction[x] for x in self.law.support if self.law(x) == 0):
            raise MarkovError("direction must vanish on zero-mass labels")

    def score(self, x: Label) -> Fraction:
        # Only evaluate this quotient on positive support.
        return self.direction[x] / self.law(x)

    @property
    def information(self) -> Fraction:
        return sum(
            (self.direction[x] * self.score(x) for x in self.law.support if self.law(x)), ZERO
        )

    def record(self) -> dict[str, Any]:
        return {
            "mass": [str(self.law(x)) for x in self.law.support],
            "direction": [str(self.direction[x]) for x in self.law.support],
            "score": [str(self.score(x)) if self.law(x) else None for x in self.law.support],
            "information": str(self.information),
        }

    def through(self, kernel: FiniteKernel) -> tuple[_Tangent, dict[str, Any]]:
        output = _Tangent(
            kernel.predictive(self.law),
            {
                y: sum((self.direction[x] * kernel(x, y) for x in kernel.source), ZERO)
                for y in kernel.target
            },
        )
        # Evaluate the squared residual independently of the information difference.
        loss = ZERO
        for x in kernel.source:
            for y in kernel.target:
                weight = self.law(x) * kernel(x, y)
                if weight:
                    loss += weight * (self.score(x) - output.score(y)) ** 2
        return output, {
            **output.record(),
            "loss": str(loss),
            "preserved": loss == 0,
            "balance_holds": self.information == output.information + loss,
        }


def check_directional_fisher(
    prior: FiniteLaw,
    direction: Sequence[Fraction],
    kernels: Sequence[FiniteKernel],
    composite: FiniteKernel,
) -> dict[str, Any]:
    """Compare direct and staged local sensitivity (instance-checked).

    Vary only the prior along a two-sided affine path. Entries of the derivative
    follow prior label order. The supplied composite must use the same endpoints.
    """
    if not kernels:
        raise MarkovError("expected at least one fixed kernel")
    if len(direction) != len(prior.support) or not all(isinstance(d, Fraction) for d in direction):
        raise MarkovError("provide one Fraction per prior direction entry")
    start = _Tangent(prior, dict(zip(prior.support, direction, strict=True)))
    staged = start
    stages = []
    for kernel in kernels:
        staged, record = staged.through(kernel)
        stages.append(record)
    direct, combined = start.through(composite)
    passed = (
        direct == staged
        and combined["balance_holds"]
        and all(stage["balance_holds"] for stage in stages)
    )
    return {
        "claim_status": "instance-checked",
        "status": "passed" if passed else "failed",
        "prior": start.record(),
        "stages": stages,
        "direct": combined,
    }
