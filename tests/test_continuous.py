"""Tests for parameter-level exact rational linear-Gaussian algebra."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from categorical_gnn import continuous as cg


def test_stochastic_dynamics_exemplar_matches_exact_cleared_kalman_relation() -> None:
    model = cg.stochastic_dynamics_model()
    report = cg.analyze_linear_gaussian(model)
    assert report["passed"]
    assert report["state_dim"] == 2
    assert report["obs_dim"] == 2
    assert report["constraints"]["holds"]

    # Innovation covariance S = H P H^T + R = [[7/10, 1/2], [1/2, 7/10]], det S = 6/25.
    kp = report["kalman_from_prior"]
    assert kp["status"] == "unique"
    assert kp["innovation_cov"] == (
        (Fraction(7, 10), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(7, 10)),
    )
    assert kp["det_S"] == Fraction(6, 25)
    assert kp["cleared_relation_holds"]
    assert kp["posterior_cov_pd"]
    # Exact Kalman gain K = P H^T S^{-1} = [[5/12, 5/12], [0, 0]].
    assert kp["gain"] == (
        (Fraction(5, 12), Fraction(5, 12)),
        (Fraction(0), Fraction(0)),
    )

    # Cross-check float agreement against numpy matrix arithmetic.
    f_arr = np.array([[float(x) for x in row] for row in model.F])
    h_arr = np.array([[float(x) for x in row] for row in model.H])
    q_arr = np.array([[float(x) for x in row] for row in model.Q])
    r_arr = np.array([[float(x) for x in row] for row in model.R])
    p_arr = np.array([[float(x) for x in row] for row in model.prior_cov])
    s_np = h_arr @ p_arr @ h_arr.T + r_arr
    k_np = p_arr @ h_arr.T @ np.linalg.inv(s_np)
    k_exact = np.array([[float(x) for x in row] for row in kp["gain"]])
    assert np.allclose(k_exact, k_np, atol=1e-12)

    p_step_np = f_arr @ p_arr @ f_arr.T + q_arr
    p_step_exact = np.array([[float(x) for x in row] for row in report["predicted_state"]["cov"]])
    assert np.allclose(p_step_exact, p_step_np, atol=1e-12)


def test_singular_innovation_covariance_reports_singular_status() -> None:
    # Degenerate zero observation noise and rank-1 H yield singular S.
    model = cg.LinearGaussianModel(
        name="singular_obs",
        F=cg.as_matrix(((1, 0), (0, 1))),
        H=cg.as_matrix(((1, 0), (1, 0))),
        Q=cg.as_matrix(((1, 0), (0, 1))),
        R=cg.as_matrix(((0, 0), (0, 0))),
        prior_mean=cg.as_vector((0, 0)),
        prior_cov=cg.as_matrix(((1, 0), (0, 1))),
    )
    assert not cg.check_constraints(model)["holds"]
    kp = cg.kalman_gain(model)
    assert kp["status"] == "singular"
    assert kp["det_S"] == Fraction(0)
    assert kp["gain"] is None
    assert not kp["cleared_relation_holds"]


def test_symmetry_and_sylvester_minors_reject_invalid_covariances() -> None:
    asym = cg.as_matrix(((1, 2), (0, 1)))
    assert not cg.is_symmetric(asym)
    assert not cg.is_positive_definite(asym)

    indef = cg.as_matrix(((1, 2), (2, 1)))
    assert cg.is_symmetric(indef)
    assert cg.leading_principal_minors(indef) == (Fraction(1), Fraction(-3))
    assert not cg.is_positive_definite(indef)

    # Row-swap pivoting branch in determinant and inverse.
    perm = cg.as_matrix(((0, 1), (1, 0)))
    assert cg.determinant(perm) == Fraction(-1)
    assert cg.invert_matrix(perm) == perm


def test_parse_linear_gaussian_text_round_trips_gnn_block() -> None:
    gnn_text = """
## ModelName
Stochastic Dynamics

## InitialParameterization
F={((1, 0.1), (0, 0.9))}
H={((1, 0), (1, 0))}
Q={((0.1, 0), (0, 0.1))}
R={((0.2, 0), (0, 0.2))}
prior_mean={(0, 0)}
prior_cov={((0.5, 0), (0, 1))}

## Footer
done
"""
    parsed = cg.parse_linear_gaussian_text(gnn_text, name="stochastic_dynamics")
    assert parsed == cg.stochastic_dynamics_model()


def test_continuous_validation_errors() -> None:
    with pytest.raises(cg.ContinuousModelError, match="vector must be non-empty"):
        cg.as_vector(())
    with pytest.raises(cg.ContinuousModelError, match="matrix must be non-empty"):
        cg.as_matrix(())
    with pytest.raises(cg.ContinuousModelError, match="equal length"):
        cg.as_matrix(((1, 2), (3,)))
    with pytest.raises(cg.ContinuousModelError, match="do not match"):
        cg.mat_add(cg.as_matrix(((1,),)), cg.as_matrix(((1, 2),)))
    with pytest.raises(cg.ContinuousModelError, match="do not match"):
        cg.mat_sub(cg.as_matrix(((1,),)), cg.as_matrix(((1, 2),)))
    with pytest.raises(cg.ContinuousModelError, match="cannot multiply matrices"):
        cg.mat_mul(cg.as_matrix(((1, 2),)), cg.as_matrix(((1, 2),)))
    with pytest.raises(cg.ContinuousModelError, match="cannot multiply matrix"):
        cg.mat_vec(cg.as_matrix(((1, 2),)), cg.as_vector((1,)))
    with pytest.raises(cg.ContinuousModelError, match="positive"):
        cg.identity_matrix(0)
    with pytest.raises(cg.ContinuousModelError, match="square matrix"):
        cg.determinant(cg.as_matrix(((1, 2),)))
    with pytest.raises(cg.ContinuousModelError, match="square matrix"):
        cg.leading_principal_minors(cg.as_matrix(((1, 2),)))
    with pytest.raises(cg.ContinuousModelError, match="square matrix"):
        cg.invert_matrix(cg.as_matrix(((1, 2),)))
    assert not cg.is_symmetric(cg.as_matrix(((1, 2),)))
    with pytest.raises(cg.ContinuousModelError, match="missing linear-Gaussian"):
        cg.parse_linear_gaussian_text("## InitialParameterization\nF={((1,),)}\n")
    with pytest.raises(cg.ContinuousModelError, match="cannot parse parameter"):
        cg.parse_linear_gaussian_text("## InitialParameterization\nF={((1,}\n")
    with pytest.raises(cg.ContinuousModelError, match="F must have shape"):
        cg.LinearGaussianModel(
            name="bad_f",
            F=cg.as_matrix(((1,),)),
            H=cg.as_matrix(((1, 0),)),
            Q=cg.as_matrix(((1, 0), (0, 1))),
            R=cg.as_matrix(((1,),)),
            prior_mean=cg.as_vector((0, 0)),
            prior_cov=cg.as_matrix(((1, 0), (0, 1))),
        )
    with pytest.raises(cg.ContinuousModelError, match="H must have"):
        cg.LinearGaussianModel(
            name="bad_h",
            F=cg.as_matrix(((1, 0), (0, 1))),
            H=cg.as_matrix(((1,),)),
            Q=cg.as_matrix(((1, 0), (0, 1))),
            R=cg.as_matrix(((1,),)),
            prior_mean=cg.as_vector((0, 0)),
            prior_cov=cg.as_matrix(((1, 0), (0, 1))),
        )
    with pytest.raises(cg.ContinuousModelError, match="Q must have shape"):
        cg.LinearGaussianModel(
            name="bad_q",
            F=cg.as_matrix(((1, 0), (0, 1))),
            H=cg.as_matrix(((1, 0),)),
            Q=cg.as_matrix(((1,),)),
            R=cg.as_matrix(((1,),)),
            prior_mean=cg.as_vector((0, 0)),
            prior_cov=cg.as_matrix(((1, 0), (0, 1))),
        )
    with pytest.raises(cg.ContinuousModelError, match="R must have shape"):
        cg.LinearGaussianModel(
            name="bad_r",
            F=cg.as_matrix(((1, 0), (0, 1))),
            H=cg.as_matrix(((1, 0),)),
            Q=cg.as_matrix(((1, 0), (0, 1))),
            R=cg.as_matrix(((1, 0), (0, 1))),
            prior_mean=cg.as_vector((0, 0)),
            prior_cov=cg.as_matrix(((1, 0), (0, 1))),
        )
    with pytest.raises(cg.ContinuousModelError, match="prior_cov must have shape"):
        cg.LinearGaussianModel(
            name="bad_p",
            F=cg.as_matrix(((1, 0), (0, 1))),
            H=cg.as_matrix(((1, 0),)),
            Q=cg.as_matrix(((1, 0), (0, 1))),
            R=cg.as_matrix(((1,),)),
            prior_mean=cg.as_vector((0, 0)),
            prior_cov=cg.as_matrix(((1,),)),
        )
