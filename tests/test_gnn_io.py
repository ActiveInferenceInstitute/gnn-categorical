"""Reading the repository's GNN models through the pinned extractor."""

import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from categorical_gnn.arithmetic import decimal_rationals
from categorical_gnn.generative import GenerativeTheories, shape_of
from categorical_gnn.gnn_io import (
    MODELS,
    GnnError,
    action_outer,
    connection_schema,
    load,
    load_factorized,
)
from categorical_gnn.logic import fragment
from categorical_gnn.schema import schema_theory

NAMES = sorted(path.stem for path in MODELS.glob("*.md") if path.stem not in {"README", "AGENTS"})


def test_distributed_sources_bind_every_upstream_model_to_its_digest():
    manifest = json.loads((MODELS / "sources.json").read_text())
    assert manifest["source_license"] == "Apache-2.0"
    records = manifest["files"]
    expected = {
        path.relative_to(MODELS.parent).as_posix()
        for directory in (MODELS, MODELS / "factorized")
        for path in directory.glob("*.md")
        if path.stem not in {"README", "AGENTS"}
    }
    assert len(records) == len(expected) == 18
    assert {record["path"] for record in records} == expected
    for record in records:
        path = MODELS.parent / record["path"]
        assert record["source"].startswith("input/gnn_files/")
        assert Path(record["source"]).name == path.name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]


def test_wheel_requirements_match_locked_source_revisions():
    root = MODELS.parent
    config = tomllib.loads((root / "pyproject.toml").read_text())
    pins = config["tool"]["uv"]["sources"]
    assert (root / "requirements-source-pins.txt").read_text().splitlines() == [
        f"{name} @ git+{spec['git']}@{spec['rev']}" for name, spec in pins.items()
    ]


def test_the_repository_ships_models():
    assert "actinf_pomdp_agent" in NAMES and len(NAMES) >= 5


@pytest.mark.parametrize("name", NAMES)
def test_every_model_loads_and_has_a_schema(name):
    model = load(name)
    assert model.name and len(model.sha256) == 64 and "A" in model.tensors
    schema = connection_schema(model)
    assert set(model.variables) <= set(schema.objects)
    directed = sum(kind == ">" for _, kind, _ in model.connections)
    undirected = sum(kind == "-" for _, kind, _ in model.connections)
    assert len(schema.arrows) == directed + 2 * undirected
    assert len(schema.objects) == len(model.variables) + undirected
    assert fragment(schema_theory(schema)) == "schema"
    shape_of(model.tensors)


@pytest.mark.parametrize("name", NAMES)
def test_load_records_the_order_of_b_that_model_parameters_declare(name):
    """``declared_b_order`` is the ``b_tensor_order`` line of ``ModelParameters``, or ``None``.

    The expectation is read from the file text. The repository files spell the order by its
    full name, which is the name GNN's alias table resolves it to.
    """
    text = (MODELS / f"{name}.md").read_text(encoding="utf-8")
    parameters = text.split("## ModelParameters", 1)[1].split("\n## ", 1)[0]
    lines = [
        line.split(":", 1)[1].strip()
        for line in parameters.splitlines()
        if line.strip().startswith("b_tensor_order:")
    ]
    assert load(name).declared_b_order == (lines[0] if lines else None)


def test_the_action_outer_reading_declares_no_other_order():
    """``action_outer`` moves ``B`` into ``[next][previous][action]``, whatever was declared."""
    source = load("two_state_bistable")
    assert source.declared_b_order == "action_next_state_previous_state"
    assert action_outer(source).declared_b_order is None


def test_the_two_readings_of_a_three_axis_transition_tensor():
    """The declared-order reading of the POMDP exemplar is not column stochastic."""
    declared = load("actinf_pomdp_agent")
    outer = action_outer(declared)
    rationals = decimal_rationals()

    def failing(model):
        theories = GenerativeTheories(shape_of(model.tensors), rationals)
        return {s.name for s, _ in theories.model(model.tensors).violations(theories.stochastic)}

    assert "unit:B" in failing(declared)
    assert "unit:B" not in failing(outer)
    assert outer.tensors["A"] == declared.tensors["A"] and outer.sha256 == declared.sha256


def test_loading_failures_are_reported(tmp_path):
    with pytest.raises(GnnError):
        load("no_such_model")
    broken = tmp_path / "broken.md"
    broken.write_text("# not a GNN file\n", encoding="utf-8")
    with pytest.raises(GnnError):
        load(broken)
    with pytest.raises(GnnError):
        action_outer(load("markov_chain"))


@pytest.mark.parametrize(
    ("model", "reader", "value", "literal", "parameter"),
    [
        ("markov_chain.md", load, "0.5, 0.3", "0.500000000000000001, 0.3", "D"),
        (
            "factorized/tmaze_epistemic.md",
            load_factorized,
            "D_ctx={(0.5, 0.5)}",
            "D_ctx={(5.00000000000000001e-1, 0.5)}",
            "D_ctx",
        ),
    ],
)
def test_readers_refuse_tensor_literals_that_lose_decimal_precision(
    tmp_path, model, reader, value, literal, parameter
):
    name = Path(model).name
    source = tmp_path / name
    document = (MODELS / model).read_text(encoding="utf-8")
    source.write_text(document.replace(value, literal), encoding="utf-8")

    with pytest.raises(GnnError, match=rf"{parameter} literal .* loses precision"):
        reader(source)


def test_load_reports_dropped_tensors_without_silently_discarding_them(tmp_path):
    base = (MODELS / "static_perception.md").read_text(encoding="utf-8")
    # Every copied repository model has no dropped tensors.
    for name in NAMES:
        assert load(name).dropped_tensors == ()
    # Adding a regime-indexed transition tensor B_regime or continuous F is reported.
    augmented = base.replace(
        "D={(0.5, 0.5)}",
        "D={(0.5, 0.5)}\nB_regime={((1.0, 0.0), (0.0, 1.0))}\nF={((1.0, 0.0), (0.0, 1.0))}",
    )
    path = tmp_path / "partial.md"
    path.write_text(augmented, encoding="utf-8")
    model = load(path)
    assert model.dropped_tensors == ("B_regime", "F")
    assert action_outer(model).dropped_tensors == ("B_regime", "F")
