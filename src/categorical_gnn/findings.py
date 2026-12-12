"""Results that combine several modules: classifications, GNN comparisons, tying, fibers.

:mod:`categorical_gnn.analysis` decides each sequent in each authored model. This
module reads those decisions and the GNN package's own canonical reading side by side
and turns them into the records the manuscript's later tables and figures use. Every
function computes on the repository's models; nothing here is typed in.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import factorized, gnn_canonical, gnn_export, gnn_io, gnn_tying, pretty, tying
from .analysis import model_paths
from .arithmetic import decimal_rationals, float64, grid, modular
from .generative import ACTION, OUTCOME, STATE, GenerativeTheories, dimensions, exact, shape_of

COIN = {"A": ((1.0, 0.5), (0.0, 0.5)), "D": (0.5, 0.5)}
TOLERANCE_KEY, EXACT_KEY, RATIONAL_KEY = "float64_tol", "float64", "rationals"
SCALE = 1.00008
PROBABILITY_TENSORS = ("A", "B", "D", "E")

TIED_FILE = gnn_io.MODELS / "tied" / "tied_transition.md"
"""A model authored in this repository whose GNN file declares ties and fixes."""

TIED_NAME = "Tied Transition"
TIED_TENSORS = {
    "A": ((1.0, 0.0), (0.0, 1.0)),
    "B": (((1.0, 1.0), (0.5, 0.5)), ((0.0, 0.0), (0.5, 0.5))),
    "D": (0.5, 0.5),
}
TIED_DECLARATIONS = """\
# The transition does not depend on the action.
B[0,0,0] = B[0,0,1]
B[0,1,0] = B[0,1,1]
B[1,0,0] = B[1,0,1]
B[1,1,0] = B[1,1,1]
# The likelihood never reports one state as the other.
A[0,1] = A[1,0] = 0.0
"""


def _stochastic(results: list[Mapping[str, Any]] | None, key: str) -> bool | None:
    if not results:
        return None
    return bool(next(r for r in results if r["key"] == key)["stochastic_model"])


def classify(book: Mapping[str, Any]) -> dict[str, list[str]]:
    """Sort the models by how they relate to the stochastic theory.

    ``stochastic`` models satisfy it in the declared reading over the rationals.
    ``rounding`` models do so and fail it under exact floating point. ``orientation``
    models fail it as declared over the rationals and satisfy it with the action axis
    first. ``deficit`` models fail it over the rationals in every reading they have.
    ``float_only`` models satisfy it under exact floating point in some reading in
    which they fail it over the rationals.
    """
    classes: dict[str, list[str]] = {
        name: [] for name in ("stochastic", "rounding", "orientation", "deficit", "float_only")
    }
    for model in book["models"]:
        readings = [model["results"], model["action_outer"]]
        declared = _stochastic(model["results"], RATIONAL_KEY)
        outer = _stochastic(model["action_outer"], RATIONAL_KEY)
        if declared:
            classes["stochastic"].append(model["name"])
            if not _stochastic(model["results"], EXACT_KEY):
                classes["rounding"].append(model["name"])
        elif outer:
            classes["orientation"].append(model["name"])
        else:
            classes["deficit"].append(model["name"])
        if any(
            _stochastic(r, EXACT_KEY) and not _stochastic(r, RATIONAL_KEY) for r in readings if r
        ):
            classes["float_only"].append(model["name"])
    return classes


def _columns(name: str, tensor: Any) -> list[tuple[str, list[float]]]:
    """The law columns of a probability tensor, labeled by their conditioning indices."""
    dims = dimensions(tensor)
    if len(dims) == 1:
        return [("", list(tensor))]
    if len(dims) == 2:
        return [(f"s{j}", [tensor[i][j] for i in range(dims[0])]) for j in range(dims[1])]
    return [
        (f"s{j},u{k}", [tensor[i][j][k] for i in range(dims[0])])
        for j in range(dims[1])
        for k in range(dims[2])
    ]


def column_sum_records(tolerance: float, models_dir: Path | None = None) -> list[dict[str, Any]]:
    """How far each law column is from one, as a left-folded float and as an exact rational.

    A three-axis transition tensor is taken in the action-first reading when the
    stochastic theory accepts that reading over the rationals and rejects the declared
    one, so that an axis-order mismatch is not drawn as a normalization error.
    """
    records: list[dict[str, Any]] = []
    for path in model_paths(models_dir):
        model = gnn_io.load(path)
        tensors = dict(model.tensors)
        report = gnn_canonical.orientation_report(model)
        if report.three_axis:
            declared, outer = report.reading("declared"), report.reading("action_outer")
            if not declared.unit_holds and outer.applicable and outer.unit_holds:
                tensors = dict(gnn_io.action_outer(model).tensors)
        for name in ("A", "B", "D", "E"):
            if name not in tensors:
                continue
            for label, column in _columns(name, tensors[name]):
                total = 0.0
                exact_total = Fraction(0)
                for value in column:
                    total = total + value
                    exact_total += Fraction(repr(float(value)))
                records.append(
                    {
                        "model": path.stem,
                        "tensor": name,
                        "column": label,
                        "float_deviation": abs(total - 1.0),
                        "rational_deviation": abs(exact_total - 1),
                        "tolerance": tolerance,
                    }
                )
    return records


def deviating(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the tensors that have a column whose sum differs from one in either arithmetic."""
    keep = {
        (record["model"], record["tensor"])
        for record in records
        if record["float_deviation"] or record["rational_deviation"]
    }
    return [record for record in records if (record["model"], record["tensor"]) in keep]


def fiber_records() -> list[dict[str, Any]]:
    """Sizes of the fibers of the evaluation reduct for the coin shape over the grid."""
    theories = GenerativeTheories(shape_of(COIN), exact(grid(2)))
    counts: Counter[str] = Counter()
    for tensors in theories.enumerate_architecture():
        model = theories.model(tensors)
        if not model.is_model(theories.stochastic):
            continue
        law = theories.evaluation.reduct(model)
        values = [law.apply("p", (o,)) for o in theories.shape.indices(OUTCOME)]
        counts["(" + ", ".join(str(v) for v in values) + ")"] += 1
    return [{"law": law, "count": count} for law, count in sorted(counts.items())]


def canonical_comparison(models_dir: Path | None = None) -> dict[str, Any]:
    """This package's exact verdicts next to what GNN's canonical builder does on load."""
    rows = []
    for path in model_paths(models_dir):
        model = gnn_io.load(path)
        report = gnn_canonical.canonical_report(model)
        orientation = gnn_canonical.orientation_report(model)
        changed = {
            name: comparison.max_change
            for name, comparison in report.tensors.items()
            if comparison.max_change
        }
        rows.append(
            {
                "name": model.name,
                "builder_error": report.builder_error,
                "renormalized": sorted(changed),
                "largest_change": max(changed.values(), default=0.0),
                "authored_exact": all(
                    c.authored_unit
                    for name, c in report.tensors.items()
                    if name in PROBABILITY_TENSORS and c.authored_unit is not None
                ),
                "canonical_exact": all(
                    c.canonical_unit
                    for name, c in report.tensors.items()
                    if name in PROBABILITY_TENSORS and c.canonical_unit is not None
                ),
                "gnn_orientation": orientation.gnn_orientation if orientation.three_axis else None,
                "b_source_order": report.b_source_order,
            }
        )
    probe = gnn_canonical.canonical_report(gnn_io.load(model_paths(models_dir)[0]))
    return {
        "mass_tolerance": probe.mass_tolerance,
        "stochasticity_tolerance": probe.stochasticity_tolerance,
        "models": rows,
    }


def collision_demo(name: str = "simple_mdp") -> dict[str, Any]:
    """Two files that GNN's canonical builder merges and the stochastic theory separates.

    The second file is the first with every column of ``A`` scaled by a factor inside
    GNN's mass tolerance. Both are written with the exporter, read back, and compared.
    """
    model = gnn_io.load(name)
    original, scaled = gnn_canonical.scaled_column_pair(model.tensors, "A", SCALE)
    with tempfile.TemporaryDirectory() as folder:
        left = gnn_io.load(gnn_export.write_gnn(Path(folder) / "left.md", "Left", original))
        right = gnn_io.load(gnn_export.write_gnn(Path(folder) / "right.md", "Right", scaled))
        report = gnn_canonical.collision(left, right)
    return {
        "model": model.name,
        "factor": SCALE,
        "merged": sorted(report.merged),
        "separated": sorted(report.separated),
        "left_unit": bool(report.left_unit.get("A")),
        "right_unit": bool(report.right_unit.get("A")),
        "canonical_gap": report.canonical_gap,
        "indistinguishable": bool(report.indistinguishable),
    }


def round_trip(models_dir: Path | None = None) -> dict[str, int]:
    """Export every model, validate the file with GNN, and read it back.

    Preserve the source's transition-order declaration, including an absent declaration,
    and the stored tensor entries.
    """
    total = valid = equal = 0
    with tempfile.TemporaryDirectory() as folder:
        for path in model_paths(models_dir):
            model = gnn_io.load(path)
            text = gnn_export.to_gnn(
                model.name,
                model.tensors,
                b_order=model.declared_b_order,
                b_comments=model.transition_comments,
            )
            written = Path(folder) / path.name
            written.write_text(text, encoding="utf-8")
            total += 1
            valid += gnn_canonical.validate_gnn(text, path.name).valid
            equal += gnn_io.load(written).tensors == model.tensors
    return {"models": total, "valid": valid, "equal": equal}


def exported_class() -> dict[str, int]:
    """Write every stochastic coin model over the grid as a GNN file and read each back."""
    theories = GenerativeTheories(shape_of(COIN), exact(grid(2)))
    members = [
        tensors
        for tensors in theories.enumerate_architecture()
        if theories.model(tensors).is_model(theories.stochastic)
    ]
    rationals = decimal_rationals()
    with tempfile.TemporaryDirectory() as folder:
        paths = gnn_export.export_models(theories, members, folder, "coin")
        valid = stochastic = 0
        for path in paths:
            loaded = gnn_io.load(path)
            valid += gnn_canonical.validate_gnn_file(path).valid
            over_q = GenerativeTheories(shape_of(loaded.tensors), rationals)
            stochastic += over_q.model(loaded.tensors).is_model(over_q.stochastic)
    return {"members": len(members), "files": len(paths), "valid": valid, "stochastic": stochastic}


def tying_records() -> list[dict[str, Any]]:
    """Parameter and model counts of one architecture under structural hypotheses.

    The shape has two states, two outcomes and two actions with tensors ``A`` and
    ``B``, over the integers modulo two, where every model can be listed.
    """
    tensors = {"A": ((1.0, 0.0), (0.0, 1.0)), "B": (((1.0, 1.0), (0.0, 0.0)),) * 2}
    theories = GenerativeTheories(shape_of(tensors), exact(modular(2)))
    base = theories.architecture
    independent, _ = tying.action_independent(theories, base=base)
    symmetric, _ = tying.symmetric(theories, "B", base=base)
    both, _ = tying.symmetric(theories, "B", base=independent)
    sparse, _ = tying.zero_pattern(theories, "A", ((0, 1), (1, 0)), base=base)
    levels = [
        ("architecture", base),
        ("action-independent B", independent),
        ("symmetric B", symmetric),
        ("both", both),
        ("diagonal A", sparse),
    ]
    return [
        {
            "hypothesis": label,
            "dimension": tying.dimension(theories, theory),
            "models": tying.count_models(theories, theory),
        }
        for label, theory in levels
    ]


FACTORIZED = gnn_io.MODELS / "factorized"
"""GNN's own examples with several state factors and modalities, copied unchanged."""


def factorized_paths(directory: Path | None = None) -> list[Path]:
    """The factorized GNN files of a directory, sorted by name, without the guides."""
    folder = FACTORIZED if directory is None else directory
    return sorted(p for p in folder.glob("*.md") if p.name not in ("README.md", "AGENTS.md"))


def factorized_records(directory: Path | None = None) -> list[dict[str, Any]]:
    """One record per factorized file: its bound shape, its verdicts and its predictions."""
    return [factorized.record(path) for path in factorized_paths(directory)]


def factorized_gnn_readings(directory: Path | None = None) -> list[dict[str, Any]]:
    """GNN's reading of each three-axis transition tensor beside this package's reading.

    One record per tensor of each factorized file. ``same`` says that GNN's renderer and
    :func:`categorical_gnn.factorized.bind` read the same tensor from the source file.
    When they differ, ``gnn_stochastic`` says whether the model with GNN's reading is a
    model of the stochastic theory over the rationals. ``exported_same`` says that the
    two agree on the file this package writes back, which declares the order.
    """
    rationals = decimal_rationals()
    records = []
    with tempfile.TemporaryDirectory() as folder:
        for path in factorized_paths(directory):
            bound = factorized.load(path)
            written = Path(folder) / path.name
            written.write_text(
                gnn_export.to_gnn_factorized(
                    bound.source.name, bound.shape, bound.tensors, bound.roles
                ),
                encoding="utf-8",
            )
            source = gnn_canonical.factorized_transition_readings(path)
            exported = gnn_canonical.factorized_transition_readings(written)
            for name, reading in source.items():
                theirs = reading.get("reading")
                same = theirs == bound.tensors[name]
                stochastic = None
                if theirs is not None and not same:
                    other = replace(bound, tensors={**bound.tensors, name: theirs})
                    stochastic = bool(factorized.verdict(other, rationals)["stochastic_model"])
                records.append(
                    {
                        "file": path.name,
                        "tensor": name,
                        "declared": bool(reading["declared"]),
                        "source_order": reading.get("source_order"),
                        "error": reading.get("error"),
                        "same": same,
                        "gnn_stochastic": stochastic,
                        "exported_same": exported[name].get("reading") == bound.tensors[name],
                    }
                )
    return records


def factorized_canonical_comparison(directory: Path | None = None) -> dict[str, Any]:
    """Compare every factorized file with GNN's canonical builder and tensor helpers."""
    rows = []
    for path in factorized_paths(directory):
        report = gnn_canonical.factorized_canonical_report(path)
        clean_tensors = {
            name: {k: v for k, v in info.items() if k != "canonical"}
            for name, info in report["tensors"].items()
        }
        rows.append({**report, "tensors": clean_tensors})
    return {
        "builder_function": "gnn.render.pomdp_contract.build_canonical_pomdp_spec",
        "accepted_count": sum(bool(r["builder_accepts_factorized"]) for r in rows),
        "models": rows,
    }


def factorized_collision_demo() -> dict[str, Any]:
    """Two factorized files merged by GNN's normalization and separated by exact lawfulness."""
    source = next(p for p in factorized_paths() if p.name == "multi_agent_coordination.md")
    bound = factorized.load(source)
    target = "D_agent1"
    scaled_vec = tuple(float(x) * SCALE for x in bound.tensors[target])
    scaled_tensors = {**bound.tensors, target: scaled_vec}
    with tempfile.TemporaryDirectory() as folder:
        left_path = Path(folder) / "left.md"
        right_path = Path(folder) / "right.md"
        left_path.write_text(
            gnn_export.to_gnn_factorized(
                "Factorized Left", bound.shape, bound.tensors, bound.roles
            ),
            encoding="utf-8",
        )
        right_path.write_text(
            gnn_export.to_gnn_factorized(
                "Factorized Right", bound.shape, scaled_tensors, bound.roles
            ),
            encoding="utf-8",
        )
        report = gnn_canonical.factorized_collision(left_path, right_path)
    return {"model": bound.source.name, "tensor": target, "factor": SCALE, **report}


def factorized_round_trip(directory: Path | None = None) -> dict[str, int]:
    """Export every factorized model, validate the file with GNN, and read it back.

    ``equal`` counts the files that bind again to the same shape, the same roles and the
    same tensors. A transition literal that the source file stored one matrix per action
    is written in the order that puts the action axis last, so it reads back as declared.
    """
    total = valid = equal = 0
    with tempfile.TemporaryDirectory() as folder:
        for path in factorized_paths(directory):
            bound = factorized.load(path)
            text = gnn_export.to_gnn_factorized(
                bound.source.name, bound.shape, bound.tensors, bound.roles
            )
            written = Path(folder) / path.name
            written.write_text(text, encoding="utf-8")
            back = factorized.load(written)
            total += 1
            valid += gnn_canonical.validate_gnn(text, path.name).valid
            equal += (back.shape, back.roles, back.tensors) == (
                bound.shape,
                bound.roles,
                bound.tensors,
            ) and all(reading == factorized.DECLARED for reading in back.readings.values())
    return {"models": total, "valid": valid, "equal": equal}


def tied_document() -> str:
    """The text of :data:`TIED_FILE`: the tied model written by the exporter."""
    return gnn_export.to_gnn(TIED_NAME, TIED_TENSORS, tying=TIED_DECLARATIONS)


def tied_file_record(path: Path | None = None) -> dict[str, Any]:
    """What the ``Tying`` section of a GNN file declares, and whether the file keeps it.

    The file is read through the GNN package, its declarations are turned into a theory
    over each arithmetic, and the file's own tensors are tested against that theory.
    Over the integers modulo two every assignment is listed and the models are counted.
    The file is then written back by the exporter, validated by GNN and read again.
    """
    model = gnn_io.load(TIED_FILE if path is None else path)
    if model.tying is None:
        raise ValueError(f"{model.path.name} has no Tying section")
    declared = gnn_tying.parse(model.tying)
    shape = shape_of(model.tensors)
    arithmetics = [
        ("rationals", decimal_rationals()),
        ("float64", float64()),
        ("grid", grid(2)),
    ]
    holds = {}
    for key, arithmetic in arithmetics:
        theories = GenerativeTheories(shape, arithmetic)
        holds[key] = gnn_tying.satisfied(theories, model.tying, model.tensors)[0]
    listed = GenerativeTheories(shape, exact(modular(2)))
    theory = gnn_tying.model_theory(listed, model.tying)
    written = gnn_export.to_gnn(
        model.name,
        model.tensors,
        tying=model.tying,
        b_order=model.declared_b_order,
        b_comments=model.transition_comments,
    )
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / model.path.name
        copy.write_text(written, encoding="utf-8")
        back = gnn_io.load(copy)
    rationals = GenerativeTheories(shape, decimal_rationals())
    same = back.tying is not None and gnn_tying.content(
        rationals, gnn_tying.model_theory(rationals, back.tying)
    ) == gnn_tying.content(rationals, gnn_tying.model_theory(rationals, model.tying))
    return {
        "file": model.path.name,
        "model": model.name,
        "entries": shape.entry_count,
        "tie_lines": sum(1 for chain in declared.ties if len(chain) > 1),
        "fix_lines": len(declared.fixes),
        "dimension": tying.dimension(listed, theory),
        "models": tying.count_models(listed, theory),
        "holds": holds,
        "gnn_valid": bool(gnn_canonical.validate_gnn(written, model.path.name).valid),
        "tensors_equal": back.tensors == model.tensors,
        "declarations_equal": bool(same),
        "normal_form": gnn_tying.render(rationals, gnn_tying.model_theory(rationals, model.tying)),
    }


def structural_facts(models_dir: Path | None = None) -> dict[str, list[str]]:
    """Which authored models satisfy each structural hypothesis over the rationals."""
    rationals = decimal_rationals()
    facts: dict[str, list[str]] = {"action_independent": [], "deterministic_b": []}
    for path in model_paths(models_dir):
        model = gnn_io.load(path)
        for reading in (model, _outer(model)):
            if reading is None or "B" not in reading.tensors:
                continue
            try:
                theories = GenerativeTheories(shape_of(reading.tensors), rationals)
            except ValueError:
                continue
            if ACTION in theories.shape.sizes and len(dimensions(reading.tensors["B"])) == 3:
                theory, _ = tying.action_independent(theories, base=theories.architecture)
                if tying.satisfied_by(theories, theory, reading.tensors)[0]:
                    facts["action_independent"].append(model.name)
            theory, _ = tying.deterministic(theories, "B", base=theories.architecture)
            if tying.satisfied_by(theories, theory, reading.tensors)[0]:
                facts["deterministic_b"].append(model.name)
    return {key: sorted(set(names)) for key, names in facts.items()}


def _outer(model: gnn_io.GnnModel) -> gnn_io.GnnModel | None:
    try:
        return gnn_io.action_outer(model)
    except gnn_io.GnnError:
        return None


def sequent_family_records(names: tuple[str, ...]) -> list[dict[str, Any]]:
    """Sequent counts by family for the three theories of chosen models over the rationals."""
    records: list[dict[str, Any]] = []
    rationals = decimal_rationals()
    for name in names:
        model = gnn_io.load(name)
        theories = GenerativeTheories(shape_of(model.tensors), rationals)
        levels = (
            ("Arch", theories.architecture),
            ("Stoch", theories.stochastic),
            ("Fixed", theories.fixed(model.tensors)),
        )
        for label, theory in levels:
            counts = Counter(pretty.sequent_family(sequent) for sequent in theory.sequents)
            records.extend(
                {"model": model.name, "theory": label, "family": family, "count": count}
                for family, count in sorted(counts.items())
            )
    return records


def coin_listing() -> str:
    """The stochastic theory of the coin shape over the grid, as a Markdown table."""
    theories = GenerativeTheories(shape_of(COIN), exact(grid(2)))
    return pretty.theory_markdown(theories.stochastic, limit_per_family=2)


def sizes_text(shape_sizes: Mapping[str, int]) -> str:
    """Index-set sizes in the order states, outcomes, actions."""
    return ", ".join(f"{k}={shape_sizes[k]}" for k in (STATE, OUTCOME, ACTION) if k in shape_sizes)
