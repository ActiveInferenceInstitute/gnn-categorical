"""Assemble a build bundle: ledger, manuscript variables and figures.

A bundle is one directory that holds everything the manuscript renderer needs and
everything a reader needs to audit a number: ``ledger.json``,
``manuscript-variables.json`` and ``figures/``. Each value is computed here or in
:mod:`categorical_gnn.analysis`. The manuscript sources are scanned for typed
numerals and for tokens the bundle does not define before anything is rendered.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import analysis, atlas, diagrams, figures, findings, gnn_io, lean_library, ledger, plots
from .arithmetic import grid, modular
from .fep_formal_bridge import load_crosswalk, ontology_conformance, verify_crosswalk
from .generative import GenerativeTheories, exact, shape_of
from .placeholders import syntax_problems, tokens

ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT = ROOT / "docs" / "manuscript"
RELATION_MEANING = {
    "mirrors": "the Python object restates the Lean definition",
    "instance-checks": "tests check a Lean theorem on finite cases",
    "corresponds": "same subject at a different scope",
}
COLUMN_LABELS = {
    "float64": "float, exact",
    "float64_tol": "float, tolerance",
    "rationals": "rationals",
}
TOWER_TENSORS = {"A": ((1.0,), (0.0,)), "D": (1.0,)}


class BuildError(RuntimeError):
    """The bundle cannot be built from the current sources."""


def crosswalk_variables() -> dict[str, str]:
    """Counts of crosswalk entries, after verifying every entry against the Lean sources."""
    if problems := verify_crosswalk():
        raise BuildError("the FEP_Formal crosswalk does not verify: " + "; ".join(problems))
    entries = load_crosswalk().entries
    with_lean = [entry for entry in entries if entry.lean_declaration]
    relations = Counter(entry.relation for entry in with_lean)
    rows = [
        f"| {relation} | {count} | {RELATION_MEANING.get(str(relation), str(relation))} |"
        for relation, count in sorted(relations.items())
    ]
    rows.append(
        f"| no Lean counterpart | {len(entries) - len(with_lean)} | "
        "a construction of this package with nothing to compare against in Lean |"
    )
    return {
        "CROSSWALK_ENTRIES": str(len(entries)),
        "CROSSWALK_LEAN": str(len(with_lean)),
        "CROSSWALK_NO_LEAN": str(len(entries) - len(with_lean)),
        "CROSSWALK_RELATION_ROWS": "\n".join(rows),
    }


def corpus_variables(models_dir: Path | None = None) -> dict[str, str]:
    """The source snapshot revision recorded in ``models/sources.json``."""
    directory = gnn_io.MODELS if models_dir is None else Path(models_dir)
    manifest = directory / "sources.json"
    try:
        raw = manifest.read_text(encoding="utf-8")
    except OSError as error:
        raise BuildError(
            f"cannot read the corpus manifest {manifest}: {error.strerror or error}"
        ) from error
    try:
        record = json.loads(raw)
    except json.JSONDecodeError as error:
        raise BuildError(f"the corpus manifest {manifest} is not valid JSON: {error}") from error
    revision = record.get("revision") if isinstance(record, dict) else None
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise BuildError(
            f"the corpus manifest {manifest} has no valid 40-character source revision"
        )
    return {"SAMPLE_CORPUS_REVISION": revision[:12]}


def exemplar_variables(name: str = "actinf_pomdp_agent") -> dict[str, str]:
    """Facts about the POMDP exemplar that the prose quotes directly."""
    model = gnn_io.load(name)
    prefix = ledger.slug(name)
    report = ontology_conformance(model)
    bindings = "; ".join(
        f"{b.variable} requires {b.required_term} and is "
        + ("not bound" if b.bound_term is None else f"bound to {b.bound_term}")
        for b in report.bindings
    )
    prior = model.tensors["D"]
    if len(set(prior)) != 1:
        raise BuildError(f"{name} no longer has a constant prior; revise the prose that quotes it")
    return {
        f"{prefix}_ONTOLOGY_REPORT": bindings,
        f"{prefix}_UNIFORM_LITERAL": repr(prior[0]),
    }


def coin_variables() -> dict[str, str]:
    """Counts for the two-state coin example, by enumeration over the grid with halves."""
    tensors = {"A": ((1.0, 0.5), (0.0, 0.5)), "D": (0.5, 0.5)}
    arithmetic = exact(grid(2))
    theories = GenerativeTheories(shape_of(tensors), arithmetic)
    assignments = list(theories.enumerate_architecture())
    stochastic = sum(theories.model(t).is_model(theories.stochastic) for t in assignments)
    return {
        "COIN_ENTRIES": str(theories.shape.entry_count),
        "COIN_ARITHMETIC_SIZE": str(len(theories.base.elements("R"))),
        "COIN_ASSIGNMENTS": str(len(assignments)),
        "COIN_STOCHASTIC_MODELS": str(stochastic),
    }


def _names(names: list[str]) -> str:
    """A list of model names as prose."""
    if not names:
        return "none"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _float_text(value: float) -> str:
    """A float for prose: two significant digits in scientific notation, as code."""
    return f"`{value:.1e}`" if value else "`0`"


def findings_variables(book: Mapping[str, Any]) -> dict[str, str]:
    """Variables for the classification, GNN comparison, export and tying results."""
    classes = findings.classify(book)
    values: dict[str, str] = {}
    for key, names in classes.items():
        values[f"CLASS_{key.upper()}_COUNT"] = str(len(names))
        values[f"CLASS_{key.upper()}_MODELS"] = _names(names)
    canonical = findings.canonical_comparison()
    rows = canonical["models"]
    renormalized = [row for row in rows if row["renormalized"]]
    refused = [row for row in rows if row["builder_error"]]
    broken = [row for row in rows if row["authored_exact"] and not row["canonical_exact"]]
    ambiguous = [row for row in rows if row["gnn_orientation"] == "ambiguous"]
    three_axis = [row for row in rows if row["gnn_orientation"] is not None]
    values.update(
        {
            "GNN_MASS_TOLERANCE": _float_text(canonical["mass_tolerance"]),
            "GNN_STOCHASTICITY_TOLERANCE": _float_text(canonical["stochasticity_tolerance"]),
            "GNN_RENORMALIZED_COUNT": str(len(renormalized)),
            "GNN_RENORMALIZED_LARGEST": _float_text(
                max((row["largest_change"] for row in renormalized), default=0.0)
            ),
            "GNN_EXACTNESS_BROKEN_LARGEST": _float_text(
                max((row["largest_change"] for row in broken), default=0.0)
            ),
            "GNN_BUILDER_REFUSED_COUNT": str(len(refused)),
            "GNN_EXACTNESS_BROKEN_COUNT": str(len(broken)),
            "GNN_EXACTNESS_BROKEN_MODELS": _names([row["name"] for row in broken]),
            "GNN_THREE_AXIS_COUNT": str(len(three_axis)),
            "GNN_AMBIGUOUS_COUNT": str(len(ambiguous)),
            "GNN_CANONICAL_ROWS": "\n".join(
                "| {} | {} | {} | {} | {} |".format(
                    row["name"],
                    "refused" if row["builder_error"] else ", ".join(row["renormalized"]) or "none",
                    _float_text(row["largest_change"]),
                    "yes" if row["authored_exact"] else "no",
                    "yes" if row["canonical_exact"] else "no",
                )
                for row in rows
            ),
        }
    )
    demo = findings.collision_demo()
    if not demo["indistinguishable"]:
        raise BuildError("the collision example no longer merges; revise the prose that uses it")
    values.update(
        {
            "COLLISION_MODEL": demo["model"],
            "COLLISION_FACTOR": f"`{demo['factor']!r}`",
            "COLLISION_TENSORS": ", ".join(demo["merged"]),
        }
    )
    trip = findings.round_trip()
    exported = findings.exported_class()
    values.update(
        {
            "EXPORT_MODELS": str(trip["models"]),
            "EXPORT_VALID": str(trip["valid"]),
            "EXPORT_EQUAL": str(trip["equal"]),
            "EXPORT_CLASS_MEMBERS": str(exported["members"]),
            "EXPORT_CLASS_VALID": str(exported["valid"]),
            "EXPORT_CLASS_STOCHASTIC": str(exported["stochastic"]),
        }
    )
    tied = findings.tying_records()
    values["TYING_ROWS"] = "\n".join(
        f"| {row['hypothesis']} | {row['dimension']} | {row['models']} |" for row in tied
    )
    declared = findings.tied_file_record()
    if not (
        all(declared["holds"].values())
        and declared["gnn_valid"]
        and declared["tensors_equal"]
        and declared["declarations_equal"]
    ):
        raise BuildError("the tied model no longer keeps its declarations; revise the prose")
    values.update(
        {
            "TIED_FILE": f"`{declared['file']}`",
            "TIED_ENTRIES": str(declared["entries"]),
            "TIED_TIE_LINES": str(declared["tie_lines"]),
            "TIED_FIX_LINES": str(declared["fix_lines"]),
            "TIED_DIMENSION": str(declared["dimension"]),
            "TIED_MODELS": str(declared["models"]),
        }
    )
    values.update(factorized_variables(list(book["factorized"])))
    readings = findings.factorized_gnn_readings()
    differing = [r for r in readings if not r["same"]]
    if any(
        r["declared"] or r["source_order"] != "action_previous_state_next_state" for r in differing
    ):
        raise BuildError(
            "GNN and the loader now differ on a tensor in another way than the manuscript "
            "describes (an undeclared literal read previous-first); revise the prose"
        )
    if any(r["gnn_stochastic"] is not True for r in differing):
        raise BuildError(
            "the stochastic theory now rejects GNN's reading of a tensor on which it differs "
            "from the loader, so the theory decides between the two; revise the prose"
        )
    values.update(
        {
            "FACTORIZED_GNN_TENSORS": str(len(readings)),
            "FACTORIZED_GNN_SAME": str(sum(bool(r["same"]) for r in readings)),
            "FACTORIZED_GNN_DIFFERENT": ", ".join(
                f"`{r['tensor']}` of `{Path(r['file']).stem}`" for r in differing
            )
            or "none",
            "FACTORIZED_GNN_DIFFERENT_STOCHASTIC": str(
                sum(bool(r["gnn_stochastic"]) for r in differing)
            ),
            "FACTORIZED_GNN_DIFFERENT_COUNT": str(len(differing)),
            "FACTORIZED_GNN_EXPORTED_SAME": str(sum(bool(r["exported_same"]) for r in readings)),
        }
    )
    factored = findings.factorized_round_trip()
    values.update(
        {
            "FACTORIZED_EXPORT_MODELS": str(factored["models"]),
            "FACTORIZED_EXPORT_VALID": str(factored["valid"]),
            "FACTORIZED_EXPORT_EQUAL": str(factored["equal"]),
        }
    )
    facts = findings.structural_facts()
    values.update(
        {
            "ACTION_INDEPENDENT_COUNT": str(len(facts["action_independent"])),
            "ACTION_INDEPENDENT_MODELS": _names(facts["action_independent"]),
            "DETERMINISTIC_B_COUNT": str(len(facts["deterministic_b"])),
            "DETERMINISTIC_B_MODELS": _names(facts["deterministic_b"]),
            "COIN_THEORY_LISTING": findings.coin_listing(),
        }
    )
    return values


def factorized_variables(records: list[dict[str, Any]]) -> dict[str, str]:
    """Manuscript variables for the factorized models: a count and two tables."""
    if not records:
        raise BuildError("no factorized model was found")
    rows, laws = [], []
    for record in records:
        exact, floating = record["verdicts"]["rationals"], record["verdicts"]["float64"]
        if not (exact["architecture_model"] and exact["fixing_holds"]):
            raise BuildError(f"{record['file']} does not satisfy its own entry sequents")
        if exact["unpredicted"]:
            raise BuildError(
                f"{record['file']} has likelihoods without a prediction "
                f"({sorted(exact['unpredicted'])}); the table of predicted laws would omit them"
            )
        rows.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                Path(record["file"]).stem.replace("_", " "),
                len(record["state_factors"]),
                len(record["modalities"]),
                len(record["tensors"]),
                record["entries"],
                exact["stochastic_sequents"],
                "yes" if exact["stochastic_model"] else "no",
                "yes" if floating["stochastic_model"] else "no",
            )
        )
        for name, prediction in exact["predictions"].items():
            laws.append(
                "| `{}` | `{}` | {} | {} |".format(
                    Path(record["file"]).stem,
                    name,
                    ", ".join(_fraction_text(value) for value in prediction["law"]),
                    "yes" if prediction["law_is_model"] else "no",
                )
            )
    moved = [
        f"`{name}` of `{Path(r['file']).stem}`"
        for r in records
        for name, reading in r["readings"].items()
        if reading == "action-outer"
    ]
    refuted = [
        f"`{name}` of `{Path(r['file']).stem}`"
        for r in records
        for name, holds in r["action_outer_stochastic"].items()
        if not holds
    ]
    mirrored = [entry for record in records for entry in record["mirror"].values()]
    steps = [record["step"] for record in records]
    joints = [record["joint"] for record in records]
    if not all(joint["implied"] for joint in joints):
        raise BuildError(
            "a factorized model is stochastic and a formed field of its joint payload fails, "
            "against the Lean statement joint_payload_of_isStochastic_abd; check the binding"
        )
    if any(
        (field["formed"] or field["declared"]) if name == "E" else not field["formed"]
        for joint in joints
        for name, field in joint["fields"].items()
    ):
        raise BuildError(
            "a factorized file now declares a habit, or a field of a joint payload is not "
            "formed; the manuscript says neither happens, so revise the prose"
        )
    if any("error" in r["conformance"] for r in records):
        raise BuildError(
            "a factorized file has no description to conform to; the manuscript reports the "
            "conformance conditions for every file, so revise the prose"
        )
    inverted = [record["posteriors"] for record in records]
    if any(p["sound"] != p["defined"] for p in inverted):
        raise BuildError(
            "a posterior of a factorized file fails its checks; the manuscript says each "
            "defined posterior sums to one and each marginal satisfies its translated formula"
        )
    if any(p["single_fails"] != p["cases"] - p["defined"] for p in inverted):
        raise BuildError(
            "an undefined posterior of a factorized file is reported as an inconsistency; "
            "the manuscript says every undefined case here has single-valuedness fail as "
            "the theory predicts, never the inconsistent case"
        )
    return {
        "FACTORIZED_POSTERIOR_CASES": str(sum(p["cases"] for p in inverted)),
        "FACTORIZED_POSTERIOR_DEFINED": str(sum(p["defined"] for p in inverted)),
        "FACTORIZED_POSTERIOR_UNDEFINED": str(sum(p["cases"] - p["defined"] for p in inverted)),
        "FACTORIZED_POSTERIOR_SINGLE_FAILS": str(sum(p["single_fails"] for p in inverted)),
        "FACTORIZED_CONFORM_FILES": str(sum(bool(r["conformance"]["holds"]) for r in records)),
        "FACTORIZED_WELLFORMED_FILES": str(
            sum(bool(r["conformance"]["well_formed"]) for r in records)
        ),
        "FACTORIZED_CONFORM_TENSORS": str(sum(len(r["conformance"]["tensors"]) for r in records)),
        "FACTORIZED_CONFORM_DECLARED": str(
            sum(r["conformance"]["declared_as_expected"] for r in records)
        ),
        "FACTORIZED_CONFORM_PARAMETERIZED": str(
            sum(r["conformance"]["parameterized"] for r in records)
        ),
        "FACTORIZED_CONFORM_MISMATCHES": "; ".join(
            f"`{name}` of `{Path(r['file']).stem}`, declared with dimensions "
            f"{', '.join(str(n) for n in entry['declared'] or ['none'])} where the description "
            f"gives {', '.join(str(n) for n in entry['expected'] or ['nothing'])}"
            for r in records
            for name, entry in r["conformance"]["tensors"].items()
            if not entry["declared_as_expected"]
        )
        or "none",
        "FACTORIZED_JOINT_FIELDS": str(sum(joint["formed"] for joint in joints)),
        "FACTORIZED_JOINT_HOLDING": str(sum(joint["holding"] for joint in joints)),
        "FACTORIZED_JOINT_HABITS": str(sum(joint["fields"]["E"]["formed"] for joint in joints)),
        "FACTORIZED_JOINT_LARGEST": str(
            max(
                (f.get("entries", 0) for joint in joints for f in joint["fields"].values()),
                default=0,
            )
        ),
        "FACTORIZED_STEP_DIAGRAMS": str(sum("error" not in s for s in steps)),
        "FACTORIZED_STEP_AGREE": str(sum(bool(s.get("agree")) for s in steps)),
        "FACTORIZED_MIRROR_PREDICTIONS": str(len(mirrored)),
        "FACTORIZED_MIRROR_AGREE": str(sum(bool(entry["agree"]) for entry in mirrored)),
        "FACTORIZED_COUNT": str(len(records)),
        "FACTORIZED_ROWS": "\n".join(rows),
        "FACTORIZED_LAW_ROWS": "\n".join(laws),
        "FACTORIZED_STOCHASTIC_COUNT": str(
            sum(bool(r["verdicts"]["rationals"]["stochastic_model"]) for r in records)
        ),
        "FACTORIZED_MOVED": ", ".join(moved) or "none",
        "FACTORIZED_REFUTED_READINGS": ", ".join(refuted) or "none",
    }


def _fraction_text(value: str) -> str:
    """``p/q`` as inline mathematics; an integer ``p/1`` as ``p``."""
    numerator, _, denominator = value.partition("/")
    return f"${numerator}$" if denominator in ("", "1") else f"${numerator}/{denominator}$"


def test_count() -> str:
    """The number of tests pytest collects, from a collection-only run."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=600,
        check=False,
    )
    match = re.search(r"^(\d+) tests? collected", result.stdout, re.MULTILINE)
    if result.returncode != 0 or match is None:
        raise BuildError("pytest could not collect the test suite:\n" + result.stdout[-2000:])
    return match[1]


def variables(book: Mapping[str, Any]) -> dict[str, str]:
    """Every manuscript variable: the ledger's, the crosswalk's and the exemplar's."""
    merged = dict(ledger.manuscript_variables(book))
    for extra in (
        crosswalk_variables(),
        corpus_variables(),
        exemplar_variables(),
        coin_variables(),
        lean_library.variables(),
        findings_variables(book),
        {"TEST_COUNT": test_count()},
    ):
        if clash := set(extra) & set(merged):
            raise BuildError(f"manuscript variables defined twice: {sorted(clash)}")
        merged.update(extra)
    return merged


def tower_rows() -> list[dict[str, Any]]:
    """Sequent and model counts for the smallest shape over the integers modulo two."""
    theories = GenerativeTheories(shape_of(TOWER_TENSORS), exact(modular(2)))
    assignments = list(theories.enumerate_architecture())
    authored = {"A": ((1,), (0,)), "D": (1,)}
    levels = [
        ("Architecture", theories.architecture, "tensor symbols"),
        ("Stochastic", theories.stochastic, "law sequents"),
        ("Fixed", theories.fixed(authored), "entry equations"),
    ]
    return [
        {
            "name": name,
            "sequents": len(theory.sequents),
            "models": sum(theories.model(t).is_model(theory) for t in assignments),
            "via": via,
        }
        for name, theory, via in levels
    ]


def law_records(book: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One pass or fail record per model and arithmetic, for the law-check figure."""
    records = []
    for model in book["models"]:
        for result in model["results"]:
            records.append(
                {
                    "model": Path(model["file"]).stem,
                    "column": COLUMN_LABELS.get(result["key"], result["name"]),
                    "passed": bool(result["stochastic_model"]),
                }
            )
    return records


GALLERY_MODELS = (
    "markov_chain",
    "static_perception",
    "dynamic_perception",
    "bnlearn_causal_model",
    "two_state_bistable",
    "multi_armed_bandit",
)
FAMILY_MODELS = ("markov_chain", "static_perception", "two_state_bistable")
TOLERANCE = 1e-6


def theory_square() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Nodes and arrows for the square of theories and model classes of the coin shape."""
    counts = coin_variables()
    fibers = findings.fiber_records()
    laws = sum(1 for record in fibers if "overflow" not in record["law"])
    nodes = [
        {"id": "law", "label": r"$\mathbb{T}_{\mathrm{law}}$", "row": 0, "col": 0},
        {"id": "stoch", "label": r"$\mathbb{T}_{\mathrm{stoch}}$", "row": 0, "col": 1},
        {"id": "fix", "label": r"$\mathbb{T}_{\mathrm{fix}}(\theta)$", "row": 0, "col": 2},
        {
            "id": "mlaw",
            "label": "outcome laws",
            "row": 1,
            "col": 0,
            "caption": f"{laws} reached",
        },
        {
            "id": "mstoch",
            "label": "stochastic models",
            "row": 1,
            "col": 1,
            "caption": f"{counts['COIN_STOCHASTIC_MODELS']} models",
        },
        {"id": "mfix", "label": "the authored model", "row": 1, "col": 2, "caption": "1 model"},
    ]
    arrows = [
        {"source": "law", "target": "stoch", "label": r"$\iota$", "style": "interpretation"},
        {"source": "stoch", "target": "fix", "label": "entries", "style": "inclusion"},
        {"source": "mstoch", "target": "mlaw", "label": r"$\iota^{*}$", "style": "reduct"},
        {"source": "mfix", "target": "mstoch", "label": "", "style": "inclusion"},
    ]
    return nodes, arrows


def crosswalk_records() -> list[dict[str, Any]]:
    """Crosswalk entries counted by relation and kind, for the crosswalk figure."""
    counts = Counter(
        (
            entry.relation if entry.lean_declaration else None,
            entry.kind if entry.lean_declaration else None,
        )
        for entry in load_crosswalk().entries
    )
    return [
        {"relation": relation, "kind": kind, "count": count}
        for (relation, kind), count in sorted(counts.items(), key=lambda item: str(item[0]))
    ]


def make_figures(book: Mapping[str, Any], directory: Path) -> list[Path]:
    """Draw every figure the manuscript cites."""
    directory.mkdir(parents=True, exist_ok=True)
    exemplar = gnn_io.load("actinf_pomdp_agent")
    nodes, arrows = theory_square()
    shapes = [
        (name, shape_of(gnn_io.load(name).tensors))
        for name in ("markov_chain", "static_perception", "actinf_pomdp_agent")
    ]
    return [
        *atlas.draw_atlas(
            directory,
            book["routed_composition"],
            coin_variables(),
            law_records(book),
            crosswalk_records(),
        ),
        figures.draw_schema(
            gnn_io.connection_schema(exemplar), directory / "schema-actinf-pomdp-agent.png"
        ),
        plots.draw_schema_gallery(
            [
                (gnn_io.load(name).name, gnn_io.connection_schema(gnn_io.load(name)))
                for name in GALLERY_MODELS
            ],
            directory / "schema-gallery.png",
        ),
        figures.draw_law_checks(law_records(book), directory / "law-checks.png"),
        plots.draw_column_sums(
            findings.deviating(findings.column_sum_records(TOLERANCE)),
            directory / "column-sums.png",
        ),
        plots.draw_string_diagram_gallery(
            [
                (name.replace("_", " "), diagrams.generative_diagram(shape))
                for name, shape in shapes
            ],
            directory / "string-diagrams.png",
        ),
        figures.draw_theory_tower(tower_rows(), directory / "theory-tower.png"),
        plots.draw_theory_diagram(nodes, arrows, directory / "theory-square.png"),
        plots.draw_fibers(findings.fiber_records(), directory / "fibers.png"),
        plots.draw_sequent_families(
            findings.sequent_family_records(FAMILY_MODELS), directory / "sequent-families.png"
        ),
        plots.draw_tying(findings.tying_records(), directory / "tying.png"),
        plots.draw_crosswalk(crosswalk_records(), directory / "crosswalk.png"),
    ]


def manuscript_sections(directory: Path = MANUSCRIPT) -> list[Path]:
    """All graphical and numbered manuscript sources in editorial order."""
    return sorted(directory.glob("atlas_*.md")) + sorted(directory.glob("[0-9][0-9]_*.md"))


def manuscript_inputs(directory: Path = MANUSCRIPT) -> list[Path]:
    """Every manuscript source the renderer hydrates, in editorial order."""
    inputs = manuscript_sections(directory)
    preamble = directory / "preamble.md"
    if preamble.is_file():
        inputs.append(preamble)
    return inputs


def check_manuscript(names: Mapping[str, str], directory: Path = MANUSCRIPT) -> list[str]:
    """Problems that must stop a build: typed numerals, malformed and undefined variables."""
    problems = []
    for path in manuscript_inputs(directory):
        text = path.read_text(encoding="utf-8")
        for line, literal in ledger.scan_literals(text):
            problems.append(f"{path.name}:{line}: typed numeral {literal}")
        for problem in syntax_problems(text):
            problems.append(f"{path.name}: {problem}")
        for token in tokens(text):
            if token not in names:
                problems.append(f"{path.name}: undefined variable {token}")
    return problems


def build_bundle(output: Path) -> dict[str, Any]:
    """Write the ledger, the manuscript variables and the figures into ``output``."""
    output.mkdir(parents=True, exist_ok=True)
    book = analysis.build_ledger()
    if failed := [check["id"] for check in book["enumeration"] if not check["passed"]]:
        raise BuildError(f"enumeration checks failed: {failed}")
    if (slow := book["slow"]) is None:
        raise BuildError(
            "the opt-in slow enumeration tier has no stored result; run "
            "`categorical-gnn check --slow` and commit its output"
        )
    if slow["source_sha256"] != analysis.inversion_source_sha256():
        raise BuildError(
            "the stored slow enumeration result is stale against inversion.py; rerun "
            "`categorical-gnn check --slow` and commit its output"
        )
    if failed_slow := [check["id"] for check in slow["checks"] if not check["passed"]]:
        raise BuildError(f"slow enumeration checks failed: {failed_slow}")
    names = variables(book)
    if problems := check_manuscript(names):
        raise BuildError("the manuscript is not ready to render:\n" + "\n".join(problems))
    ledger.write_ledger(book, output / "ledger.json")
    (output / "manuscript-variables.json").write_text(
        json.dumps(names, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    drawn = make_figures(book, output / "figures")
    pixels = {p.name: atlas.rgb_digest(p) for p in drawn if p.name.startswith("atlas-")}
    (output / "opening-rgb.json").write_text(
        json.dumps(pixels, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "ledger": "ledger.json",
        "variables": len(names),
        "figures": sorted(path.name for path in drawn),
    }
