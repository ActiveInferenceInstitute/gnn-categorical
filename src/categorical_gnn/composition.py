"""Instance-check a declared chain of finite GNN likelihoods with exact arithmetic."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

from . import fep_formal_bridge, gnn_io
from .fisher import check_directional_fisher
from .markov import FiniteKernel, FiniteLaw, MarkovError


class CompositionError(ValueError):
    """A composition manifest or its binding to source files is invalid."""


def _labels(member: dict[str, Any], name: str) -> tuple[str, ...]:
    values = member.get(name)
    if not isinstance(values, list) or not values:
        raise CompositionError(f"{name} must be a nonempty ordered list of labels")
    if not all(isinstance(v, str) and v.strip() for v in values) or len(set(values)) != len(values):
        raise CompositionError(f"{name} labels must be distinct nonempty strings")
    return tuple(values)


def _string(member: dict[str, Any], name: str) -> str:
    value = member.get(name)
    if not isinstance(value, str) or not value.strip():
        raise CompositionError(f"missing or invalid {name}")
    return value


def _direction(values: Any) -> list[Fraction]:
    if not isinstance(values, list) or not all(
        isinstance(v, str) and re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", v) for v in values
    ):
        raise CompositionError("prior_direction must be an array of signed rational strings")
    try:
        return [Fraction(v) for v in values]
    except ValueError as error:
        raise CompositionError("invalid prior_direction") from error


def check_manifest(path: Path) -> dict[str, Any]:
    """Report exact predictive composition, instance-checked on the bound A and first D."""
    data = path.read_bytes()
    try:
        manifest = json.loads(data)
    except (ValueError, UnicodeDecodeError) as error:
        raise CompositionError(f"invalid composition JSON: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != "gnn-categorical-chain/v1":
        raise CompositionError("expected schema gnn-categorical-chain/v1")
    members = manifest.get("models")
    if not isinstance(members, list) or len(members) < 2:
        raise CompositionError("models must be an ordered array of at least two instances")
    report: dict[str, Any] = {
        "schema": "gnn-categorical-composition-evidence/v1",
        "manifest_sha256": sha256(data).hexdigest(),
        "scope": "finite single-factor A[outcome,state] chain, applied to the first model's D",
        "models": [],
    }
    kernels: list[FiniteKernel] = []
    ids: set[str] = set()
    composite: FiniteKernel | None = None
    prior: FiniteLaw | None = None
    staged: FiniteLaw | None = None
    for member in members:
        if not isinstance(member, dict):
            raise CompositionError("each model must be an object")
        identifier = _string(member, "id")
        if identifier in ids:
            raise CompositionError(f"duplicate model instance {identifier!r}")
        ids.add(identifier)
        source = path.parent / _string(member, "path")
        expected = _string(member, "sha256")
        states, outcomes = _labels(member, "states"), _labels(member, "outcomes")
        if sha256(source.read_bytes()).hexdigest() != expected:
            raise CompositionError(f"{identifier}: source digest mismatch")
        try:
            model = gnn_io.load(source)
        except gnn_io.GnnError as error:
            return {**report, "status": "unsupported", "instance": identifier, "reason": str(error)}
        if model.sha256 != expected:
            raise CompositionError(f"{identifier}: source changed during qualification")
        record = {
            "id": identifier,
            "sha256": model.sha256,
            "states": list(states),
            "outcomes": list(outcomes),
        }
        report["models"].append(record)
        if composite is not None and composite.target != states:
            return {
                **report,
                "status": "incompatible",
                "instance": identifier,
                "reason": "ordered input labels differ from the previous output labels",
            }
        try:
            kernel = FiniteKernel.from_column_tensor(states, outcomes, model.tensors["A"])
            kernels.append(kernel)
            if composite is None:
                if "D" not in model.tensors:
                    return {
                        **report,
                        "status": "unsupported",
                        "instance": identifier,
                        "reason": "first model has no prior D",
                    }
                prior = FiniteLaw.from_tensor(states, model.tensors["D"])
                composite = kernel
                staged = kernel.predictive(prior)
            else:
                assert staged is not None
                composite = kernel.comp(composite)
                staged = kernel.predictive(staged)
        except (MarkovError, TypeError) as error:
            return {
                **report,
                "status": "incompatible",
                "instance": identifier,
                "reason": str(error),
            }
    assert prior is not None and composite is not None and staged is not None
    direct = composite.predictive(prior)
    passed = direct == staged
    if "prior_direction" in manifest:
        direction = _direction(manifest["prior_direction"])
        try:
            fisher = check_directional_fisher(prior, direction, kernels, composite)
        except MarkovError as error:
            raise CompositionError(f"invalid prior_direction: {error}") from error
        report["directional_fisher"] = fisher
        passed = passed and fisher["status"] == "passed"
    crosswalk = fep_formal_bridge.load_crosswalk()
    theorem = next(row for row in crosswalk.entries if row.id == "kernel_predictive_comp")
    return {
        **report,
        "status": "passed" if passed else "failed",
        "claim_status": "instance-checked",
        "upstream_theorem": {
            "status": theorem.status,
            "declaration": theorem.lean_declaration,
            "crosswalk_id": theorem.id,
            "fep_formal_revision": crosswalk.revision,
        },
        "labels": list(direct.support),
        "direct": [str(direct.mass[x]) for x in direct.support],
        "staged": [str(staged.mass[x]) for x in staged.support],
    }
