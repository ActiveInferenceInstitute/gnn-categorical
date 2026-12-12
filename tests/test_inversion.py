"""Bayesian inversion as a translation of theories, decided over finite arithmetics."""

import math
from itertools import product

import pytest

from categorical_gnn import inversion
from categorical_gnn.arithmetic import decimal_rationals, modular
from categorical_gnn.generative import GenerativeTheories, ShapeError, exact, shape_of

SHAPE = {"A": ((1, 0), (0, 1)), "D": (1, 0)}


def theories_over(modulus):
    return GenerativeTheories(shape_of(SHAPE), exact(modular(modulus)))


def test_the_posterior_theory_has_the_four_posterior_sequents():
    theory = inversion.posterior_theory(theories_over(3))
    names = [s.name for s in theory.sequents if s.name.startswith("post:")]
    assert names == ["post:single", "post:total", "post:nonneg", "post:unit"]
    assert [p.name for p in theory.signature.predicates if p.name == "post"] == ["post"]
    translation = inversion.inversion(theories_over(3), 0)
    assert translation.source.name == "Posterior"


def test_with_invertible_evidence_the_posterior_is_bayes_rule():
    theories = theories_over(5)
    # A = [[2, 1], [4, 0]] and D = (3, 3) over Z/5: columns sum to 6 = 1 and 1, D to 6 = 1.
    tensors = {"A": ((2, 1), (4, 0)), "D": (3, 3)}
    assert theories.model(tensors).is_model(theories.stochastic)
    result = inversion.report(theories, tensors, 0)
    # Joint masses 2*3 = 1 and 1*3 = 3, evidence 4, whose inverse modulo 5 is 4.
    assert result["evidence"] == 4 and result["invertible"]
    assert result["unpreserved"] == []
    assert result["posterior"] == {"s0": [(1 * 4) % 5], "s1": [(3 * 4) % 5]}
    assert sum(v[0] for v in result["posterior"].values()) % 5 == 1


def test_with_zero_evidence_the_posterior_is_not_single_valued_or_not_total():
    theories = theories_over(3)
    # The outcome has no mass on the first state, and the prior has none on the second.
    silent = {"A": ((0, 1), (1, 0)), "D": (1, 0)}
    result = inversion.report(theories, silent, 0)
    assert result["evidence"] == 0 and not result["invertible"]
    assert result["posterior"] == {"s0": [0, 1, 2], "s1": [0, 1, 2]}
    assert "post:single" in result["unpreserved"]
    # Evidence zero with a non-zero joint mass: no value satisfies Bayes' rule.
    canceling = {"A": ((2, 1), (2, 0)), "D": (2, 2)}
    result = inversion.report(theories, canceling, 0)
    assert result["evidence"] == 0
    assert result["posterior"] == {"s0": [], "s1": []}
    assert result["unpreserved"] == ["post:total", "post:unit"]


def test_a_zero_divisor_as_evidence_fails_too():
    theories = theories_over(4)
    # Over Z/4: A = [[2, 0], [3, 1]] has columns summing to 5 = 1 and 1, D = (3, 2) to 5 = 1.
    tensors = {"A": ((2, 0), (3, 1)), "D": (3, 2)}
    assert theories.model(tensors).is_model(theories.stochastic)
    result = inversion.report(theories, tensors, 0)
    # Joint masses 2*3 = 2 and 0, evidence 2, which is not zero and divides zero.
    assert result["evidence"] == 2 and not result["invertible"]
    # 2r = 2 has the solutions 1 and 3, and 2r = 0 has 0 and 2.
    assert result["posterior"] == {"s0": [1, 3], "s1": [0, 2]}
    assert "post:single" in result["unpreserved"]
    # The other outcome has joint masses 3*3 = 1 and 1*2 = 2, evidence 3, its own inverse.
    result = inversion.report(theories, tensors, 1)
    assert result["evidence"] == 3 and result["invertible"] and result["unpreserved"] == []
    assert result["posterior"] == {"s0": [(1 * 3) % 4], "s1": [(2 * 3) % 4]}


@pytest.mark.parametrize("modulus", [2, 3, 4])
def test_the_translation_is_preserved_exactly_when_the_evidence_is_invertible(modulus):
    counts = inversion.field_check(modular(modulus), SHAPE)
    values = range(modulus)
    models = invertible = 0
    for a00, a01, a10, a11, d0, d1 in product(values, repeat=6):
        if (a00 + a10) % modulus != 1 or (a01 + a11) % modulus != 1 or (d0 + d1) % modulus != 1:
            continue
        models += 1
        for row in ((a00, a01), (a10, a11)):
            invertible += math.gcd((row[0] * d0 + row[1] * d1) % modulus, modulus) == 1
    assert counts["models"] == models == modulus**3
    assert counts["cases"] == 2 * models
    assert counts["invertible_preserved"] == invertible
    assert counts["not_invertible_failed"] == 2 * models - invertible
    assert counts["invertible_failed"] == counts["not_invertible_preserved"] == 0


def test_what_cannot_be_built_is_refused():
    rationals = GenerativeTheories(shape_of(SHAPE), decimal_rationals())
    with pytest.raises(inversion.InversionError, match="needs a finite arithmetic"):
        inversion.posterior_theory(rationals)
    with pytest.raises(inversion.InversionError, match="there is no outcome 2"):
        inversion.evidence(theories_over(3), 2)
    no_prior = GenerativeTheories(shape_of({"A": SHAPE["A"]}), exact(modular(3)))
    with pytest.raises(ShapeError, match="no tensor D"):
        inversion.inversion(no_prior, 0)
    sequent = inversion.invertible(theories_over(3), 1)
    assert sequent.name == "evidence:invertible" and sequent.context == ()


def test_over_the_rationals_the_posterior_is_computed_by_division_and_witnessed():
    from fractions import Fraction

    rationals = GenerativeTheories(shape_of(SHAPE), decimal_rationals())
    tensors = {"A": ((0.5, 0.25), (0.5, 0.75)), "D": (0.5, 0.5)}
    result = inversion.rational_posterior(rationals, tensors, 0)
    # Joint masses 1/4 and 1/8, evidence 3/8.
    assert result["evidence"] == Fraction(3, 8) and result["defined"]
    assert result["uniqueness"] == "unique"
    assert result["posterior"] == {"s0": Fraction(2, 3), "s1": Fraction(1, 3)}
    assert result["witnessed"] and result["nonneg"] and result["unit"]


def test_over_the_rationals_zero_evidence_leaves_the_posterior_undefined():
    rationals = GenerativeTheories(shape_of(SHAPE), decimal_rationals())
    silent = {"A": ((0, 1), (1, 0)), "D": (1, 0)}
    result = inversion.rational_posterior(rationals, silent, 0)
    assert result["evidence"] == 0 and not result["defined"]
    assert result["uniqueness"] == "every" and not result["inconsistent"]
    assert result["solvable"] == {"s0": True, "s1": True}
    assert result["sequents"] == {
        "post:single": False,
        "post:nonneg": False,
        "post:total": True,
        "post:unit": True,
    }
    assert "posterior" not in result
    # Zero evidence with a joint mass that is not zero has no posterior value. Negative
    # entries make it possible: the tensors need not be a model of the stochastic theory.
    # Reported as "none": an inconsistency, since non-negative masses summing to zero
    # would force every mass to be zero.
    canceling_out = {"A": ((1, -1), (0, 2)), "D": (0.5, 0.5)}
    result = inversion.rational_posterior(rationals, canceling_out, 0)
    assert result["evidence"] == 0 and result["solvable"] == {"s0": False, "s1": False}
    assert result["uniqueness"] == "none" and result["inconsistent"]
    assert result["sequents"] == {
        "post:single": True,
        "post:nonneg": True,
        "post:total": False,
        "post:unit": False,
    }


def test_the_posterior_by_division_needs_exact_rationals():
    with pytest.raises(inversion.InversionError, match="needs the exact rationals"):
        inversion.rational_posterior(theories_over(3), {"A": ((1, 0), (0, 1)), "D": (1, 0)}, 0)


def two_factor_theories(arithmetic):
    from categorical_gnn.generative import Parameter, Shape

    shape = Shape(
        {"O": 2, "S_a": 2, "S_b": 2},
        (
            Parameter("A", ("O", "S_a", "S_b"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("D_b", ("S_b",), 0),
        ),
    )
    return GenerativeTheories(shape, arithmetic)


# Outcome 0 says the two factors agree and outcome 1 that they differ.
AGREE = (((1, 0), (0, 1)), ((0, 1), (1, 0)))


def test_the_joint_posterior_and_its_marginals_over_a_field():
    theories = two_factor_theories(exact(modular(5)))
    # Priors (3, 3) and (2, 4) over Z/5: each sums to 6 = 1.
    tensors = {"A": AGREE, "D_a": (3, 3), "D_b": (2, 4)}
    assert theories.model(tensors).is_model(theories.stochastic)
    result = inversion.joint_report(theories, tensors, "A", 0)
    # Joint masses at (0, 0) and (1, 1) are 3 * 2 = 1 and 3 * 4 = 2; the evidence is 3,
    # whose inverse is 2, so the posterior is 2 and 4 there and 0 where the factors differ.
    assert result["evidence"] == 3 and result["invertible"] and result["unpreserved"] == []
    assert result["posterior"] == {
        ("s_a0", "s_b0"): [2],
        ("s_a0", "s_b1"): [0],
        ("s_a1", "s_b0"): [0],
        ("s_a1", "s_b1"): [4],
    }
    # Each marginal is the sum over the other factor: (2, 4) for both.
    for sort, names in (("S_a", ("s_a0", "s_a1")), ("S_b", ("s_b0", "s_b1"))):
        marginal = result["marginals"][sort]
        assert marginal["unpreserved"] == []
        assert marginal["posterior"] == {names[0]: [2], names[1]: [4]}
    assert result["marginals_are_sums"]


def test_without_invertible_evidence_the_joint_and_marginal_theories_fail():
    theories = two_factor_theories(exact(modular(2)))
    # Over Z/2 with both priors on the first state, the factors agree, so outcome 1 has
    # evidence zero: every value satisfies Bayes' rule at a joint state of mass zero.
    tensors = {"A": AGREE, "D_a": (1, 0), "D_b": (1, 0)}
    result = inversion.joint_report(theories, tensors, "A", 1)
    assert result["evidence"] == 0 and not result["invertible"]
    assert "post:single" in result["unpreserved"]
    assert all("post:single" in m["unpreserved"] for m in result["marginals"].values())
    assert result["posterior"][("s_a0", "s_b0")] == [0, 1]
    other = inversion.joint_report(theories, tensors, "A", 0)
    assert other["invertible"] and other["unpreserved"] == []
    counts = inversion.joint_field_check(theories, "A")
    assert counts["models"] == 64 and counts["cases"] == 128
    assert counts["invertible_preserved"] == counts["not_invertible_failed"] == 64
    assert counts["invertible_failed"] == counts["not_invertible_preserved"] == 0
    assert counts["marginals_agree"] == 128


def test_the_joint_posterior_over_the_rationals_by_division():
    from fractions import Fraction

    theories = two_factor_theories(decimal_rationals())
    tensors = {"A": AGREE, "D_a": (0.5, 0.5), "D_b": (0.25, 0.75)}
    result = inversion.rational_joint_posterior(theories, tensors, "A", 0)
    # Masses 1/8 at (0, 0) and 3/8 at (1, 1); the evidence is 1/2.
    assert result["evidence"] == Fraction(1, 2) and result["defined"]
    assert result["posterior"][("s_a0", "s_b0")] == Fraction(1, 4)
    assert result["posterior"][("s_a1", "s_b1")] == Fraction(3, 4)
    assert result["posterior"][("s_a0", "s_b1")] == 0
    assert result["marginals"] == {
        "S_a": {"s_a0": Fraction(1, 4), "s_a1": Fraction(3, 4)},
        "S_b": {"s_b0": Fraction(1, 4), "s_b1": Fraction(3, 4)},
    }
    assert result["uniqueness"] == "unique"
    assert all(result[key] for key in ("witnessed", "nonneg", "unit", "marginals_unit"))
    silent = {"A": AGREE, "D_a": (1, 0), "D_b": (1, 0)}
    # Both factors agree on their first state, so outcome 1 (the factors differ) has
    # every joint mass zero: the "every" case.
    assert inversion.rational_joint_posterior(theories, silent, "A", 1) == {
        "evidence": 0,
        "defined": False,
        "uniqueness": "every",
        "inconsistent": False,
        "solvable": {
            ("s_a0", "s_b0"): True,
            ("s_a0", "s_b1"): True,
            ("s_a1", "s_b0"): True,
            ("s_a1", "s_b1"): True,
        },
        "sequents": {
            "post:single": False,
            "post:nonneg": False,
            "post:total": True,
            "post:unit": True,
        },
    }
    with pytest.raises(inversion.InversionError, match="needs the exact rationals"):
        inversion.rational_joint_posterior(
            two_factor_theories(exact(modular(3))),
            {"A": AGREE, "D_a": (1, 0), "D_b": (1, 0)},
            "A",
            0,
        )


def test_joint_inversion_refuses_what_is_not_a_likelihood_with_priors():
    from categorical_gnn.generative import Parameter, Shape

    theories = two_factor_theories(exact(modular(2)))
    with pytest.raises(inversion.InversionError, match="D_a is not a likelihood"):
        inversion.joint_evidence(theories, "D_a", 0)
    with pytest.raises(inversion.InversionError, match="there is no outcome 2"):
        inversion.joint_evidence(theories, "A", 2)
    with pytest.raises(inversion.InversionError, match="O is not a state sort of A"):
        inversion.marginal_inversion(theories, "A", 0, "O")
    with pytest.raises(inversion.InversionError, match="needs a finite arithmetic"):
        inversion.joint_inversion(two_factor_theories(decimal_rationals()), "A", 0)
    twice = Shape(
        {"O": 2, "S": 2},
        (Parameter("A", ("O", "S", "S"), 0), Parameter("D", ("S",), 0)),
    )
    with pytest.raises(inversion.InversionError, match="lists a state sort twice"):
        inversion.joint_evidence(GenerativeTheories(twice, exact(modular(2))), "A", 0)
    lone = Shape({"O": 2, "S": 2}, (Parameter("A", ("O", "S"), 0),))
    with pytest.raises(ShapeError, match="0 probability vectors over S"):
        inversion.joint_evidence(GenerativeTheories(lone, exact(modular(2))), "A", 0)
    # With one state factor the joint translation is the single-factor one.
    single = theories_over(5)
    tensors = {"A": ((2, 1), (4, 0)), "D": (3, 3)}
    joint = inversion.joint_report(single, tensors, "A", 0)
    plain = inversion.report(single, tensors, 0)
    assert joint["evidence"] == plain["evidence"] and joint["unpreserved"] == plain["unpreserved"]
    assert [v for v in joint["posterior"].values()] == list(plain["posterior"].values())


def test_marginals_of_different_factors_are_told_apart():
    from fractions import Fraction

    # Outcome 0 says the first factor is in its first state, whatever the second is.
    first = (((1, 1), (0, 0)), ((0, 0), (1, 1)))
    theories = two_factor_theories(decimal_rationals())
    tensors = {"A": first, "D_a": (0.5, 0.5), "D_b": (0.25, 0.75)}
    result = inversion.rational_joint_posterior(theories, tensors, "A", 0)
    # Masses 1/8 and 3/8 at (0, 0) and (0, 1); the evidence is 1/2. The first factor is
    # then certain and the second keeps its prior.
    assert result["marginals"] == {
        "S_a": {"s_a0": Fraction(1), "s_a1": Fraction(0)},
        "S_b": {"s_b0": Fraction(1, 4), "s_b1": Fraction(3, 4)},
    }
    assert result["marginals_witnessed"] and result["marginals_unit"]
    finite = two_factor_theories(exact(modular(5)))
    report = inversion.joint_report(finite, {"A": first, "D_a": (3, 3), "D_b": (2, 4)}, "A", 0)
    # Masses 3 * 2 = 1 and 3 * 4 = 2, evidence 3 with inverse 2: posterior 2 and 4.
    assert report["marginals"]["S_a"]["posterior"] == {"s_a0": [1], "s_a1": [0]}
    assert report["marginals"]["S_b"]["posterior"] == {"s_b0": [2], "s_b1": [4]}
    assert report["marginals_are_sums"]
