"""Parameter-level exact rational algebra for linear-Gaussian GNN models.

Full continuous probability densities require measure theory and integration, which lie
outside coherent logic over finite carriers. The parameter-level structure of a finite-
dimensional linear-Gaussian state-space model (LGSSM) is purely algebraic over an
ordered field:

* **Architecture & constraints.** Six exact rational arrays ``F`` (``n×n``), ``H``
  (``m×n``), ``Q`` (``n×n``), ``R`` (``m×m``), ``prior_mean`` (``n``), and
  ``prior_cov`` (``n×n``). Symmetry (``M = Mᵀ``) is equational; positive definiteness is
  checked by Sylvester's criterion (positivity of all leading principal minors) over
  exact rationals.
* **Polynomial prediction translation.** One-step state prediction ``(F·μ, F·Σ·Fᵀ + Q)``
  and observation prediction ``(H·μ, H·Σ·Hᵀ + R)`` are finite polynomial terms in the
  parameter entries, with no matrix inverse or exponential.
* **Cleared-determinant Kalman gain relation.** With innovation covariance
  ``S = H·P·Hᵀ + R``, the cleared-division relation ``K·S = P·Hᵀ`` has a unique rational
  solution ``K`` exactly when ``det(S) ≠ 0`` (paralleling the cleared-evidence posterior
  relation ``r·e = A(o, s)·D(s)`` in :mod:`categorical_gnn.inversion`). When ``K`` exists,
  the Joseph-form posterior covariance ``(I - K·H)·P·(I - K·H)ᵀ + K·R·Kᵀ`` is symmetric
  and positive definite whenever ``P`` and ``R`` are.

Scope. Every computation here is ``instance-checked`` over exact rationals (``Fraction``).
Connecting parameter tuples to Gaussian probability densities on ``ℝⁿ`` or equating a
document's discretized literal ``F`` with a continuous-time matrix exponential remains
outside coherent logic (see ``docs/scope_extensions.md``).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

Vector = tuple[Fraction, ...]
Matrix = tuple[tuple[Fraction, ...], ...]

_PARAM_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\{(.+)\}\s*$")


class ContinuousModelError(ValueError):
    """A linear-Gaussian parameter model is malformed or violates dimension constraints."""


def _to_fraction(value: int | float | str | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value.strip())
    return Fraction(str(value))


def as_vector(values: Sequence[int | float | str | Fraction]) -> Vector:
    """Convert a 1D sequence of numbers into an exact rational vector."""
    if not values:
        raise ContinuousModelError("vector must be non-empty")
    return tuple(_to_fraction(v) for v in values)


def as_matrix(rows: Sequence[Sequence[int | float | str | Fraction]]) -> Matrix:
    """Convert a 2D rectangular sequence of numbers into an exact rational matrix."""
    if not rows or not rows[0]:
        raise ContinuousModelError("matrix must be non-empty")
    width = len(rows[0])
    out: list[tuple[Fraction, ...]] = []
    for row in rows:
        if len(row) != width:
            raise ContinuousModelError("matrix rows must have equal length")
        out.append(tuple(_to_fraction(v) for v in row))
    return tuple(out)


def shape_of(matrix: Matrix) -> tuple[int, int]:
    """Return ``(rows, cols)`` of a non-empty matrix."""
    return len(matrix), len(matrix[0])


def transpose(matrix: Matrix) -> Matrix:
    """Matrix transpose ``Mᵀ``."""
    rows, cols = shape_of(matrix)
    return tuple(tuple(matrix[r][c] for r in range(rows)) for c in range(cols))


def mat_add(left: Matrix, right: Matrix) -> Matrix:
    """Entrywise matrix sum ``A + B``."""
    if shape_of(left) != shape_of(right):
        raise ContinuousModelError(
            f"matrix shapes {shape_of(left)} and {shape_of(right)} do not match"
        )
    rows, cols = shape_of(left)
    return tuple(tuple(left[r][c] + right[r][c] for c in range(cols)) for r in range(rows))


def mat_sub(left: Matrix, right: Matrix) -> Matrix:
    """Entrywise matrix difference ``A - B``."""
    if shape_of(left) != shape_of(right):
        raise ContinuousModelError(
            f"matrix shapes {shape_of(left)} and {shape_of(right)} do not match"
        )
    rows, cols = shape_of(left)
    return tuple(tuple(left[r][c] - right[r][c] for c in range(cols)) for r in range(rows))


def mat_mul(left: Matrix, right: Matrix) -> Matrix:
    """Exact rational matrix product ``A · B``."""
    l_rows, l_cols = shape_of(left)
    r_rows, r_cols = shape_of(right)
    if l_cols != r_rows:
        raise ContinuousModelError(
            f"cannot multiply matrices of shape {(l_rows, l_cols)} and {(r_rows, r_cols)}"
        )
    return tuple(
        tuple(
            sum((left[i][k] * right[k][j] for k in range(l_cols)), Fraction(0))
            for j in range(r_cols)
        )
        for i in range(l_rows)
    )


def mat_vec(matrix: Matrix, vector: Vector) -> Vector:
    """Exact rational matrix-vector product ``M · v``."""
    rows, cols = shape_of(matrix)
    if cols != len(vector):
        raise ContinuousModelError(
            f"cannot multiply matrix of shape {(rows, cols)} by vector of length {len(vector)}"
        )
    return tuple(
        sum((matrix[i][k] * vector[k] for k in range(cols)), Fraction(0)) for i in range(rows)
    )


def identity_matrix(size: int) -> Matrix:
    """Return the ``size × size`` rational identity matrix."""
    if size <= 0:
        raise ContinuousModelError("identity size must be positive")
    return tuple(tuple(Fraction(1 if i == j else 0) for j in range(size)) for i in range(size))


def is_symmetric(matrix: Matrix) -> bool:
    """Equational symmetry check: ``M`` is square and ``M[i, j] == M[j, i]``."""
    rows, cols = shape_of(matrix)
    if rows != cols:
        return False
    return all(matrix[i][j] == matrix[j][i] for i in range(rows) for j in range(i + 1, cols))


def determinant(matrix: Matrix) -> Fraction:
    """Exact rational determinant via Gaussian elimination with pivoting."""
    rows, cols = shape_of(matrix)
    if rows != cols:
        raise ContinuousModelError(f"determinant requires a square matrix, got {(rows, cols)}")
    work = [list(row) for row in matrix]
    det = Fraction(1)
    for col in range(rows):
        pivot = None
        for r in range(col, rows):
            if work[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            det = -det
        piv_val = work[col][col]
        det *= piv_val
        for r in range(col + 1, rows):
            factor = work[r][col] / piv_val
            if factor != 0:
                for c in range(col, rows):
                    work[r][c] -= factor * work[col][c]
    return det


def leading_principal_minors(matrix: Matrix) -> tuple[Fraction, ...]:
    """Leading principal minors ``det(M[:k, :k])`` for ``k = 1, ..., n``."""
    rows, cols = shape_of(matrix)
    if rows != cols:
        raise ContinuousModelError(f"minors require a square matrix, got {(rows, cols)}")
    return tuple(
        determinant(tuple(tuple(matrix[r][:k]) for r in range(k))) for k in range(1, rows + 1)
    )


def is_positive_definite(matrix: Matrix) -> bool:
    """Sylvester's criterion over exact rationals: symmetric with all leading minors ``> 0``."""
    return is_symmetric(matrix) and all(m > 0 for m in leading_principal_minors(matrix))


def invert_matrix(matrix: Matrix) -> Matrix | None:
    """Exact rational inverse ``M⁻¹``, or ``None`` if ``M`` is singular."""
    rows, cols = shape_of(matrix)
    if rows != cols:
        raise ContinuousModelError(f"inverse requires a square matrix, got {(rows, cols)}")
    aug = [
        list(matrix[r]) + [Fraction(1 if r == c else 0) for c in range(rows)] for r in range(rows)
    ]
    for col in range(rows):
        pivot = None
        for r in range(col, rows):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        aug[col] = [entry / piv_val for entry in aug[col]]
        for r in range(rows):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * rows)]
    return tuple(tuple(row[rows:]) for row in aug)


@dataclass(frozen=True)
class LinearGaussianModel:
    """Exact rational parameter tuple of a passive linear-Gaussian state-space model."""

    name: str
    F: Matrix
    H: Matrix
    Q: Matrix
    R: Matrix
    prior_mean: Vector
    prior_cov: Matrix

    def __post_init__(self) -> None:
        n = len(self.prior_mean)
        m, h_cols = shape_of(self.H)
        if shape_of(self.F) != (n, n):
            raise ContinuousModelError(f"F must have shape {(n, n)}, got {shape_of(self.F)}")
        if h_cols != n:
            raise ContinuousModelError(f"H must have {n} columns, got {h_cols}")
        if shape_of(self.Q) != (n, n):
            raise ContinuousModelError(f"Q must have shape {(n, n)}, got {shape_of(self.Q)}")
        if shape_of(self.R) != (m, m):
            raise ContinuousModelError(f"R must have shape {(m, m)}, got {shape_of(self.R)}")
        if shape_of(self.prior_cov) != (n, n):
            raise ContinuousModelError(
                f"prior_cov must have shape {(n, n)}, got {shape_of(self.prior_cov)}"
            )

    @property
    def state_dim(self) -> int:
        return len(self.prior_mean)

    @property
    def obs_dim(self) -> int:
        return len(self.H)


def check_constraints(model: LinearGaussianModel) -> dict[str, Any]:
    """Check equational symmetry and Sylvester positive-definiteness on ``Q, R, prior_cov``."""
    checks = {}
    for label, mat in (("Q", model.Q), ("R", model.R), ("prior_cov", model.prior_cov)):
        sym = is_symmetric(mat)
        minors = leading_principal_minors(mat)
        pd = sym and all(val > 0 for val in minors)
        checks[label] = {
            "symmetric": sym,
            "leading_minors": minors,
            "positive_definite": pd,
        }
    return {
        "matrices": checks,
        "holds": all(entry["positive_definite"] for entry in checks.values()),
    }


def predict_state(model: LinearGaussianModel) -> tuple[Vector, Matrix]:
    """Polynomial state-prediction translation: ``(F·μ₀, F·Σ₀·Fᵀ + Q)``."""
    mean = mat_vec(model.F, model.prior_mean)
    cov = mat_add(mat_mul(mat_mul(model.F, model.prior_cov), transpose(model.F)), model.Q)
    return mean, cov


def predict_observation(
    model: LinearGaussianModel,
    *,
    state_mean: Vector | None = None,
    state_cov: Matrix | None = None,
) -> tuple[Vector, Matrix]:
    """Polynomial observation-prediction translation: ``(H·μ, H·P·Hᵀ + R)``."""
    mu = model.prior_mean if state_mean is None else state_mean
    cov = model.prior_cov if state_cov is None else state_cov
    obs_mean = mat_vec(model.H, mu)
    obs_cov = mat_add(mat_mul(mat_mul(model.H, cov), transpose(model.H)), model.R)
    return obs_mean, obs_cov


def kalman_gain(
    model: LinearGaussianModel,
    *,
    predicted_cov: Matrix | None = None,
) -> dict[str, Any]:
    """Solve and check the cleared-determinant Kalman relation ``K · S = P · Hᵀ``.

    ``S = H · P · Hᵀ + R`` is the innovation covariance (with ``P = prior_cov`` by
    default). When ``det(S) ≠ 0``, returns the unique exact rational matrix ``K`` together
    with verification that ``K · S == P · Hᵀ`` and the Joseph-form posterior covariance
    ``(I - K·H)·P·(I - K·H)ᵀ + K·R·Kᵀ``. When ``det(S) == 0``, reports ``status: "singular"``.
    """
    cov = model.prior_cov if predicted_cov is None else predicted_cov
    ht = transpose(model.H)
    cross = mat_mul(cov, ht)
    innovation_cov = mat_add(mat_mul(model.H, cross), model.R)
    det_s = determinant(innovation_cov)
    inv_s = invert_matrix(innovation_cov)
    if inv_s is None:
        return {
            "status": "singular",
            "innovation_cov": innovation_cov,
            "det_S": det_s,
            "gain": None,
            "cleared_relation_holds": False,
            "posterior_cov": None,
            "posterior_cov_pd": False,
        }
    gain = mat_mul(cross, inv_s)
    cleared_ok = mat_mul(gain, innovation_cov) == cross
    eye = identity_matrix(model.state_dim)
    i_kh = mat_sub(eye, mat_mul(gain, model.H))
    post_cov = mat_add(
        mat_mul(mat_mul(i_kh, cov), transpose(i_kh)),
        mat_mul(mat_mul(gain, model.R), transpose(gain)),
    )
    return {
        "status": "unique",
        "innovation_cov": innovation_cov,
        "det_S": det_s,
        "gain": gain,
        "cleared_relation_holds": cleared_ok,
        "posterior_cov": post_cov,
        "posterior_cov_pd": is_positive_definite(post_cov),
    }


def parse_linear_gaussian_text(text: str, *, name: str = "inline") -> LinearGaussianModel:
    """Parse ``F, H, Q, R, prior_mean, prior_cov`` from a GNN markdown text block."""
    in_params = False
    raw: dict[str, Any] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("## "):
            in_params = stripped == "## InitialParameterization"
            i += 1
            continue
        if not in_params or not stripped or stripped.startswith("#"):
            i += 1
            continue
        if "={" in stripped:
            chunk = [stripped]
            depth = stripped.count("{") - stripped.count("}")
            i += 1
            while depth > 0 and i < len(lines):
                chunk.append(lines[i].strip())
                depth += lines[i].count("{") - lines[i].count("}")
                i += 1
            joined = " ".join(chunk)
            match = _PARAM_ASSIGN.match(joined)
            if match:
                key, body = match.group(1), match.group(2).strip()
                if key in ("F", "H", "Q", "R", "prior_mean", "prior_cov"):
                    try:
                        parsed = ast.literal_eval(body)
                    except (SyntaxError, ValueError) as exc:
                        raise ContinuousModelError(
                            f"cannot parse parameter {key!r}: {exc}"
                        ) from exc
                    raw[key] = parsed
            continue
        i += 1
    required = ("F", "H", "Q", "R", "prior_mean", "prior_cov")
    missing = [k for k in required if k not in raw]
    if missing:
        raise ContinuousModelError(f"missing linear-Gaussian parameters: {', '.join(missing)}")
    return LinearGaussianModel(
        name=name,
        F=as_matrix(raw["F"]),
        H=as_matrix(raw["H"]),
        Q=as_matrix(raw["Q"]),
        R=as_matrix(raw["R"]),
        prior_mean=as_vector(raw["prior_mean"]),
        prior_cov=as_matrix(raw["prior_cov"]),
    )


def stochastic_dynamics_model() -> LinearGaussianModel:
    """Exact rational parameters of GNN's ``continuous/stochastic_dynamics.md`` exemplar."""
    return LinearGaussianModel(
        name="stochastic_dynamics",
        F=as_matrix(((1, "0.1"), (0, "0.9"))),
        H=as_matrix(((1, 0), (1, 0))),
        Q=as_matrix((("0.1", 0), (0, "0.1"))),
        R=as_matrix((("0.2", 0), (0, "0.2"))),
        prior_mean=as_vector((0, 0)),
        prior_cov=as_matrix((("0.5", 0), (0, 1))),
    )


def analyze_linear_gaussian(model: LinearGaussianModel) -> dict[str, Any]:
    """Run constraints, polynomial predictions, and cleared-determinant Kalman analysis."""
    constraints = check_constraints(model)
    pred_state_mean, pred_state_cov = predict_state(model)
    pred_obs_mean, pred_obs_cov = predict_observation(model)
    kalman_prior = kalman_gain(model)
    kalman_step = kalman_gain(model, predicted_cov=pred_state_cov)
    return {
        "name": model.name,
        "state_dim": model.state_dim,
        "obs_dim": model.obs_dim,
        "constraints": constraints,
        "predicted_state": {"mean": pred_state_mean, "cov": pred_state_cov},
        "predicted_observation": {"mean": pred_obs_mean, "cov": pred_obs_cov},
        "kalman_from_prior": kalman_prior,
        "kalman_after_step": kalman_step,
        "passed": (
            constraints["holds"]
            and is_positive_definite(pred_state_cov)
            and is_positive_definite(pred_obs_cov)
            and kalman_prior["status"] == "unique"
            and kalman_prior["cleared_relation_holds"]
            and kalman_prior["posterior_cov_pd"]
            and kalman_step["status"] == "unique"
            and kalman_step["cleared_relation_holds"]
            and kalman_step["posterior_cov_pd"]
        ),
    }


__all__ = [
    "ContinuousModelError",
    "LinearGaussianModel",
    "Matrix",
    "Vector",
    "analyze_linear_gaussian",
    "as_matrix",
    "as_vector",
    "check_constraints",
    "determinant",
    "identity_matrix",
    "invert_matrix",
    "is_positive_definite",
    "is_symmetric",
    "kalman_gain",
    "leading_principal_minors",
    "mat_add",
    "mat_mul",
    "mat_sub",
    "mat_vec",
    "parse_linear_gaussian_text",
    "predict_observation",
    "predict_state",
    "shape_of",
    "stochastic_dynamics_model",
    "transpose",
]
