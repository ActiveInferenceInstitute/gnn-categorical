"""Tests for static two-level hierarchical pushout presentations."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest

from categorical_gnn import hierarchical as hi
from categorical_gnn.arithmetic import decimal_rationals, modular


def test_hierarchical_pomdp_static_prior_link_over_rationals() -> None:
    report = hi.hierarchical_pomdp_static_exemplar()
    assert report["is_pushout_model"]
    assert report["is_amalgam_model"]
    assert report["amalgam_iff_holds"]
    assert report["marginal_prior_is_law"]
    assert report["predicted_obs_is_law"]
    assert report["prior_unpreserved"] == []
    assert report["prediction_unpreserved"] == []
    assert report["matches_matrix_product"]
    assert report["marginal_prior"] == (
        Fraction(2, 5),
        Fraction(1, 10),
        Fraction(2, 5),
        Fraction(1, 10),
    )
    assert sum(report["marginal_prior"]) == Fraction(1)
    assert sum(report["predicted_obs"]) == Fraction(1)


@pytest.mark.parametrize("modulus", [2, 3])
def test_two_by_two_hierarchy_over_modular_semirings(modulus: int) -> None:
    shape = hi.TwoLevelShape(n_context=2, n_state=2, n_obs=2)
    arith = modular(modulus)
    # Enumerate every valid law vector of length 2 over Z/modulus.
    laws = [(x, (1 - x) % modulus) for x in range(modulus)]
    checked = 0
    for d_upper in laws:
        for col0, col1 in product(laws, repeat=2):
            d_cond = ((col0[0], col1[0]), (col0[1], col1[1]))
            for acol0, acol1 in product(laws, repeat=2):
                a_lower = ((acol0[0], acol1[0]), (acol0[1], acol1[1]))
                rep = hi.evaluate_two_level(
                    shape, arith, d_upper=d_upper, d_cond=d_cond, a_lower=a_lower
                )
                assert rep["is_pushout_model"]
                assert rep["amalgam_iff_holds"]
                assert rep["marginal_prior_is_law"]
                assert rep["predicted_obs_is_law"]
                assert rep["matches_matrix_product"]
                checked += 1
    assert checked == modulus**5


def test_non_lawful_conditioned_prior_breaks_pushout_model_and_amalgam() -> None:
    shape = hi.TwoLevelShape(n_context=2, n_state=2, n_obs=2)
    rep = hi.evaluate_two_level(
        shape,
        decimal_rationals(),
        d_upper=(Fraction(1, 2), Fraction(1, 2)),
        # Column 1 sums to 3/2 != 1.
        d_cond=((Fraction(1, 2), Fraction(1)), (Fraction(1, 2), Fraction(1, 2))),
        a_lower=((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))),
    )
    assert not rep["is_pushout_model"]
    assert not rep["is_amalgam_model"]
    assert rep["amalgam_iff_holds"]
    assert not rep["marginal_prior_is_law"]
    assert "unit:p" in rep["prior_unpreserved"]


def test_hierarchical_validation_errors() -> None:
    with pytest.raises(hi.HierarchicalError, match="positive"):
        hi.TwoLevelShape(0, 2, 2)
    shape = hi.TwoLevelShape(2, 2, 2)
    with pytest.raises(hi.HierarchicalError, match="d_upper length"):
        hi.hierarchical_structure(
            shape,
            decimal_rationals(),
            d_upper=(Fraction(1),),
            d_cond=((Fraction(1), Fraction(1)), (Fraction(0), Fraction(0))),
            a_lower=((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))),
        )
    with pytest.raises(hi.HierarchicalError, match="d_cond must have shape"):
        hi.hierarchical_structure(
            shape,
            decimal_rationals(),
            d_upper=(Fraction(1, 2), Fraction(1, 2)),
            d_cond=((Fraction(1),), (Fraction(0),)),
            a_lower=((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))),
        )
    with pytest.raises(hi.HierarchicalError, match="a_lower must have shape"):
        hi.hierarchical_structure(
            shape,
            decimal_rationals(),
            d_upper=(Fraction(1, 2), Fraction(1, 2)),
            d_cond=((Fraction(1), Fraction(1)), (Fraction(0), Fraction(0))),
            a_lower=((Fraction(1),), (Fraction(0),)),
        )
