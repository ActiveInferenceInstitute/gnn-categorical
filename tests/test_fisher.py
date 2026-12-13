"""Independent rational checks of score transport on fixed finite channels."""

from fractions import Fraction as Q
from itertools import product

import pytest

from categorical_gnn.fisher import check_directional_fisher
from categorical_gnn.markov import FiniteKernel, FiniteLaw, MarkovError, all_kernels


def test_lossless_lumping_depends_on_direction_and_ignores_null_edges():
    prior = FiniteLaw.from_tensor("abcd", [Q(1, 4), Q(1, 4), Q(1, 2), 0])
    sensor = FiniteKernel.deterministic("abcd", "xyz", dict(zip("abcd", "xxyz", strict=True)).get)
    readout = FiniteKernel.identity("xyz")
    # Both a and b have score +2. The score on c is -2, and d has no mass.
    result = check_directional_fisher(
        prior, [Q(1, 2), Q(1, 2), Q(-1), Q(0)], [sensor, readout], sensor
    )
    assert result["status"] == "passed"
    assert result["prior"]["score"] == ["2", "2", "-2", None]
    assert result["direct"]["score"] == ["2", "-2", None]
    assert all(stage["preserved"] for stage in result["stages"])
    assert result["direct"]["information"] == "4"
    # The same sensor erases a transfer between a and b.
    lost = check_directional_fisher(prior, [Q(1), Q(-1), Q(0), Q(0)], [sensor, readout], sensor)
    assert lost["status"] == "passed"
    assert lost["direct"]["information"] == "0"
    assert lost["direct"]["loss"] == "8"  # 1/(1/4) + 1/(1/4)
    assert [stage["preserved"] for stage in lost["stages"]] == [False, True]


def test_reject_one_sided_direction_at_zero_mass():
    identity = FiniteKernel.identity("ab")
    with pytest.raises(MarkovError, match="zero-mass"):
        check_directional_fisher(
            FiniteLaw.point_mass("ab", "a"), [Q(-1), Q(1)], [identity], identity
        )


def test_equal_masses_and_information_do_not_imply_matching_scores():
    identity = FiniteKernel.identity("ab")
    swap = FiniteKernel.deterministic("ab", "ab", lambda x: "b" if x == "a" else "a")
    result = check_directional_fisher(FiniteLaw.uniform("ab"), [Q(1), Q(-1)], [identity], swap)
    assert result["direct"]["information"] == result["stages"][0]["information"] == "4"
    assert result["status"] == "failed"


def test_all_binary_pairs_on_half_grid_against_perturbed_predictions():
    # Every binary-to-binary pair with entries in {0, 1/2, 1}, at a nonuniform prior.
    prior = FiniteLaw.from_tensor("ab", [Q(1, 3), Q(2, 3)])
    delta = Q(1, 12)
    shifted = FiniteLaw.from_tensor("ab", [prior("a") + delta, prior("b") - delta])
    for first, second in product(all_kernels("ab", "ab", [0, Q(1, 2), 1]), repeat=2):
        result = check_directional_fisher(prior, [Q(1), Q(-1)], [first, second], second.comp(first))
        assert result["status"] == "passed"
        before = second.predictive(first.predictive(prior))
        after = second.predictive(first.predictive(shifted))
        slope = [(after(y) - before(y)) / delta for y in "ab"]
        assert result["direct"]["direction"] == list(map(str, slope))
        assert result["direct"]["preserved"] == all(s["preserved"] for s in result["stages"])
        assert Q(result["direct"]["loss"]) == sum(Q(s["loss"]) for s in result["stages"])
