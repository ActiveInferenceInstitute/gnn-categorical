"""The analysis layer, run on the repository's real models and cross-checked by hand."""

import json
import re
import tomllib
from fractions import Fraction
from functools import reduce
from itertools import product
from operator import add
from pathlib import Path

import pytest

from categorical_gnn import factorized, findings, gnn_io
from categorical_gnn.analysis import (
    ARITHMETICS,
    LEDGER_SCHEMA_VERSION,
    EnumerationCheck,
    Failure,
    _record,
    analyze_model,
    build_ledger,
    check_arithmetic,
    check_exit_code,
    enumeration_checks,
    format_analysis,
    format_check,
    inversion_source_sha256,
    model_paths,
    pin_of,
    read_pins,
    read_slow_checks,
    render_element,
    render_failure,
    slow_enumeration_checks,
    write_slow_checks,
)
from categorical_gnn.arithmetic import decimal_rationals, float64
from categorical_gnn.generative import (
    GenerativeTheories,
    dimensions,
    entry,
    shape_of,
)
from categorical_gnn.logic import TOP, Eq, Sequent, Var, constant

ROOT = Path(__file__).resolve().parents[1]
NAMES = [p.stem for p in model_paths()]
TOLERANCE = 1e-6
DIRECTORY_NAMES = sorted(
    p.stem for p in (ROOT / "models").glob("*.md") if p.stem not in {"README", "AGENTS"}
)


def probability_columns(tensors):
    """Every probability column of a model's tensors, read off the GNN conventions by hand.

    ``A[o][s]`` has a column per state, ``B[n][p]`` or ``B[n][p][a]`` one per previous
    state and action, and ``D`` and ``E`` are one column each. Used to count by hand how
    many repository models are stochastic in an arithmetic.
    """
    columns = []
    a = tensors["A"]
    columns += [[row[s] for row in a] for s in range(len(a[0]))]
    b = tensors.get("B")
    if b is not None and isinstance(b[0][0], tuple):
        columns += [
            [b[n][p][u] for n in range(len(b))]
            for p in range(len(b[0]))
            for u in range(len(b[0][0]))
        ]
    elif b is not None:
        columns += [[row[p] for row in b] for p in range(len(b[0]))]
    columns += [list(tensors[name]) for name in ("D", "E") if name in tensors]
    return columns


def is_stochastic_by_hand(tensors, number, one):
    """Whether every column is non-negative and its left-to-right sum equals ``one``."""
    return all(
        all(x >= 0 for x in map(number, column)) and reduce(add, map(number, column)) == one
        for column in probability_columns(tensors)
    )


def action_outer_fits(tensors):
    """Whether a three-axis ``B`` literal, read per action, has the shape of the model."""
    b = tensors.get("B")
    if b is None or len(dimensions(b)) != 3:
        return False
    actions, nexts, previous = dimensions(b)
    states = dimensions(tensors["A"])[1]
    return nexts == previous == states and ("E" not in tensors or len(tensors["E"]) == actions)


def declared_tensors(model):
    """The model's tensors with a declared three-axis ``B`` moved to canonical order."""
    tensors = dict(model.tensors)
    order = model.declared_b_order
    b = tensors.get("B")
    if (
        order in ("action_next_state_previous_state", "action_previous_state_next_state")
        and b is not None
        and isinstance(b[0][0], tuple)
    ):
        d0, d1, d2 = dimensions(b)
        if order == "action_next_state_previous_state":
            tensors["B"] = tuple(
                tuple(tuple(b[a][n][p] for a in range(d0)) for p in range(d2)) for n in range(d1)
            )
        else:
            tensors["B"] = tuple(
                tuple(tuple(b[a][p][n] for a in range(d0)) for p in range(d1)) for n in range(d2)
            )
    return tensors


@pytest.fixture(scope="module")
def models() -> dict[str, gnn_io.GnnModel]:
    return {name: gnn_io.load(name) for name in NAMES}


@pytest.fixture(scope="module")
def analyses(models: dict[str, gnn_io.GnnModel]) -> dict[str, object]:
    return {name: analyze_model(model) for name, model in models.items()}


# ---------------------------------------------------------------------------------------
# Hand oracle: column sums and predictions computed without the theories
# ---------------------------------------------------------------------------------------


def _columns(tensors, name):
    """Probability columns of A, B, D or E, in the declared GNN axis order."""
    tensor = tensors[name]
    dims = dimensions(tensor)
    if len(dims) == 1:
        return [list(tensor)]
    other = [range(n) for n in dims[1:]]
    cells = [()]
    for axis in other:
        cells = [(*c, i) for c in cells for i in axis]
    return [[entry(tensor, (o, *c)) for o in range(dims[0])] for c in cells]


def _oracle_failing(tensors, arithmetic_key):
    """Names of the probability tensors whose columns fail, by plain Python arithmetic."""
    failing, negative = set(), False
    for name in ("A", "B", "D", "E"):
        if name not in tensors:
            continue
        for column in _columns(tensors, name):
            if arithmetic_key == "rationals":
                values = [Fraction(repr(v)) for v in column]
                good = reduce(add, values) == 1
            else:
                values = column
                total = reduce(add, values)
                good = abs(total - 1.0) <= (TOLERANCE if arithmetic_key == "float64_tol" else 0.0)
            negative |= any(v < 0 for v in values)
            if not good:
                failing.add(f"unit:{name}")
    return failing, negative


def _oracle_law(tensors, arithmetic_key):
    """The predicted outcome law, as strings, by plain Python arithmetic."""
    rows, states = tensors["A"], tensors["D"]
    law = []
    for row in rows:
        if arithmetic_key == "rationals":
            terms = [
                Fraction(repr(a)) * Fraction(repr(d)) for a, d in zip(row, states, strict=True)
            ]
        else:
            terms = [a * d for a, d in zip(row, states, strict=True)]
        law.append(reduce(add, terms))
    return law


def _oracle_unpreserved(law, arithmetic_key):
    unpreserved = set()
    total = reduce(add, law)
    if arithmetic_key == "rationals":
        ok = total == 1
    else:
        ok = abs(total - 1.0) <= (TOLERANCE if arithmetic_key == "float64_tol" else 0.0)
    if not ok:
        unpreserved.add("unit:p")
    if any(v < 0 for v in law):
        unpreserved.add("nonneg:p")
    return unpreserved


# ---------------------------------------------------------------------------------------
# analyze_model
# ---------------------------------------------------------------------------------------


def test_the_repository_models_exclude_readme_and_agents(tmp_path):
    for name in ("README.md", "AGENTS.md", "zeta.md", "alpha.md"):
        (tmp_path / name).write_text("# text\n", encoding="utf-8")
    assert [p.name for p in model_paths(tmp_path)] == ["alpha.md", "zeta.md"]
    assert {"README", "AGENTS"}.isdisjoint(NAMES) and NAMES == DIRECTORY_NAMES
    assert len(NAMES) >= 5


@pytest.mark.parametrize("name", NAMES)
def test_structural_facts_match_the_parsed_model(name, models, analyses):
    model, analysis = models[name], analyses[name]
    schema = gnn_io.connection_schema(model)
    directed = [c for c in model.connections if c[1] == ">"]
    undirected = [c for c in model.connections if c[1] == "-"]
    assert (analysis.directed, analysis.undirected) == (len(directed), len(undirected))
    assert analysis.variables == len(model.variables)
    assert analysis.schema_objects == len(schema.objects) == analysis.variables + len(undirected)
    assert analysis.schema_arrows == len(schema.arrows) == len(directed) + 2 * len(undirected)
    assert analysis.schema_sorts == analysis.schema_objects
    assert analysis.schema_operations == analysis.schema_arrows
    assert analysis.schema_sequents == 0 and analysis.schema_fragment == "schema"
    assert (analysis.name, analysis.file, analysis.section) == (
        model.name,
        f"{name}.md",
        model.section,
    )
    assert analysis.path == f"models/{name}.md" and analysis.sha256 == model.sha256
    cells = sum(_product(dimensions(tensor)) for tensor in model.tensors.values())
    assert analysis.shape.entry_count == cells
    assert analysis.shape.tensors == tuple(sorted(model.tensors))


def _product(dims):
    total = 1
    for d in dims:
        total *= d
    return total


@pytest.mark.parametrize("name", NAMES)
def test_sequent_counts_agree_with_theories_built_in_the_test(name, models, analyses):
    tensors = declared_tensors(models[name])
    for key, make in ARITHMETICS:
        theories = GenerativeTheories(shape_of(tensors), make())
        result = analyses[name].result(key)
        assert result.architecture_sequents == len(theories.architecture.sequents)
        assert result.stochastic_sequents == len(theories.stochastic.sequents)
        assert result.fixed_sequents == len(theories.fixed(tensors).sequents)
        assert result.logic == make().logic and result.name == make().name
    assert [r.key for r in analyses[name].results] == ["float64", "float64_tol", "rationals"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("key", [k for k, _ in ARITHMETICS])
def test_stochastic_failures_match_the_hand_oracle(name, key, models, analyses):
    tensors = declared_tensors(models[name])
    result = analyses[name].result(key)
    failing, negative = _oracle_failing(tensors, key)
    assert {f.sequent for f in result.failing} == failing
    assert result.stochastic_model == (not failing and not negative)
    assert result.architecture_model and result.fixing_holds
    assert result.fixed_model == result.stochastic_model


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("key", [k for k, _ in ARITHMETICS])
def test_the_predicted_law_matches_the_hand_oracle(name, key, models, analyses):
    tensors = models[name].tensors
    evaluation = analyses[name].result(key).evaluation
    assert evaluation is not None
    law = _oracle_law(tensors, key)
    assert evaluation.law == tuple(render_element(v) for v in law)
    if key == "rationals":
        assert all(re.fullmatch(r"-?\d+/\d+", v) for v in evaluation.law)
    else:
        assert evaluation.law == tuple(repr(v) for v in law)
    expected = _oracle_unpreserved(law, key)
    assert set(evaluation.unpreserved) == expected
    assert evaluation.law_is_model == (not expected)


def test_the_pomdp_exemplar_fails_unit_b_as_declared_and_passes_it_action_outer(analyses):
    analysis = analyses["actinf_pomdp_agent"]
    assert analysis.action_outer is not None and analysis.action_outer_error is None
    for key, _ in ARITHMETICS:
        declared = {f.sequent for f in analysis.result(key).failing}
        outer = {f.sequent for f in next(r for r in analysis.action_outer if r.key == key).failing}
        assert "unit:B" in declared and "unit:B" not in outer
        assert {"unit:D", "unit:E"} <= outer
    first = analysis.result("float64").failing[0]
    assert first.sequent == "unit:B" and first.text.startswith("unit:B at i1=")
    assert first.witness[0].startswith("i1=") and first.witness[1].startswith("i2=")


def test_two_state_bistable_passes_in_its_declared_action_first_order(models, analyses):
    model = models["two_state_bistable"]
    assert model.declared_b_order == "action_next_state_previous_state"
    result = analyses["two_state_bistable"].result("rationals")
    assert result.stochastic_model and not result.failing
    # Reading the stored action-first literal as GNN's canonical nesting would fail.
    assert not is_stochastic_by_hand(model.tensors, lambda x: Fraction(repr(float(x))), Fraction(1))


@pytest.mark.parametrize("name", ["hmm_baseline", "markov_chain"])
def test_exact_floats_fail_unit_b_where_the_tolerance_and_rationals_pass(name, models, analyses):
    analysis = analyses[name]
    assert [f.sequent for f in analysis.result("float64").failing] == ["unit:B"]
    assert analysis.result("float64_tol").stochastic_model
    assert analysis.result("rationals").stochastic_model
    assert analysis.action_outer is None
    column = [row[0] for row in models[name].tensors["B"]]
    assert reduce(add, column) != 1.0 and abs(reduce(add, column) - 1.0) <= TOLERANCE


def test_models_without_a_three_axis_b_have_no_action_outer_reading(models, analyses):
    for name in NAMES:
        stored = models[name].tensors.get("B")
        three_axis = stored is not None and len(dimensions(stored)) == 3
        analysis = analyses[name]
        attempted = analysis.action_outer is not None or analysis.action_outer_error is not None
        assert attempted == three_axis
        assert not (analysis.action_outer is not None and analysis.action_outer_error is not None)


def test_a_three_axis_b_that_does_not_fit_the_action_outer_shape_is_reported(tmp_path):
    text = (ROOT / "models" / "static_perception.md").read_text(encoding="utf-8")
    cells = "( (0.5, 0.5, 0.5), (0.5, 0.5, 0.5) )"
    text = re.sub(r"B=\{.*?\n\}", f"B={{\n  {cells},\n  {cells}\n}}", text, flags=re.S)
    path = tmp_path / "wide_b.md"
    path.write_text(text.replace("B[2,2,2,", "B[2,2,3,"), encoding="utf-8")
    analysis = analyze_model(gnn_io.load(path), root=tmp_path)
    assert analysis.action_outer is None
    assert analysis.action_outer_error == "B has dimensions (2, 3, 2), expected (2, 2, 2)"
    assert analysis.path == "wide_b.md"
    assert "action-outer reading not possible" in format_analysis(analysis)


def test_a_path_outside_the_root_is_reported_by_directory_and_file(models):
    analysis = analyze_model(models["markov_chain"], root=ROOT / "tests")
    assert analysis.path == "models/markov_chain.md"


def test_a_model_without_a_prior_has_no_evaluation(tmp_path):
    text = (ROOT / "models" / "static_perception.md").read_text(encoding="utf-8")
    text = re.sub(r"D=\{.*?\}\n", "", text)
    path = tmp_path / "no_prior.md"
    path.write_text(text, encoding="utf-8")
    model = gnn_io.load(path)
    assert "D" not in model.tensors
    analysis = analyze_model(model, root=tmp_path)
    assert all(r.evaluation is None for r in analysis.results)
    assert "predicted outcome law" not in format_analysis(analysis)


def test_check_arithmetic_works_for_one_arithmetic_directly(models):
    result = check_arithmetic("rationals", decimal_rationals(), models["static_perception"])
    assert result.stochastic_model and result.fixed_model and not result.failing
    exact = check_arithmetic("float64", float64(), models["markov_chain"])
    assert not exact.stochastic_model and exact.fixing_holds and not exact.fixed_model


def test_analysis_is_json_ready_and_keeps_a_stable_key_set(analyses):
    data = analyses["hmm_baseline"].to_dict()
    assert isinstance(data["results"], list) and isinstance(data["shape"]["axes"]["A"], list)
    assert data["action_outer"] is None
    assert set(data) == {
        "name",
        "file",
        "path",
        "sha256",
        "section",
        "variables",
        "directed",
        "undirected",
        "schema_objects",
        "schema_arrows",
        "schema_sorts",
        "schema_operations",
        "schema_sequents",
        "schema_fragment",
        "shape",
        "results",
        "action_outer",
        "action_outer_error",
        "dropped_tensors",
        "partial",
    }
    with pytest.raises(KeyError):
        analyses["hmm_baseline"].result("float32")


def test_rendering_helpers():
    assert render_element(Fraction(3, 4)) == "3/4" and render_element(Fraction(2)) == "2/1"
    assert render_element(0.1 + 0.2) == "0.30000000000000004" and render_element("overflow") == (
        "'overflow'"
    )
    x, y = Var("x", "S"), Var("y", "U")
    rendered = render_failure(
        Sequent((x, y), TOP, Eq(constant("a"), constant("a")), "s"), {x: "s0", y: "u1"}
    )
    assert rendered == Failure("s", ("x=s0", "y=u1"), "s at x=s0, y=u1")
    assert render_failure(Sequent((), TOP, TOP, "closed"), {}).text == "closed"


def test_reports_name_the_numbers_they_show(analyses):
    text = format_analysis(analyses["actinf_pomdp_agent"])
    assert "Active Inference POMDP Agent" in text and "unit:B at i1=s1, i2=u1" in text
    assert "three-axis B read as [action][next][previous]" in text
    assert "(33333/100000, 33333/100000, 33333/100000)" in text
    assert "predicted outcome law" in format_analysis(analyses["markov_chain"])


# ---------------------------------------------------------------------------------------
# Enumeration checks
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checks() -> list[EnumerationCheck]:
    return enumeration_checks()


def test_every_enumeration_check_passes_and_states_its_scope(checks):
    assert [c.id for c in checks] == [
        "schema_models",
        "hard_coding",
        "coequalizer",
        "coequalizer_morphisms",
        "pushout",
        "pushout_morphisms",
        "pushout_transport",
        "arch_z2",
        "fixed_unique",
        "eval_fiber",
        "factorized_z2",
        "term_category",
        "finite_limits",
        "coherent_formulas",
        "inversion",
        "factorized_inversion",
    ]
    by_name = {c.id: c for c in checks}
    # An involution has 2 morphisms and 4 involutive maps on three points; a map of order
    # three has 3 morphisms and 3 such maps (the identity and two cycles); a commuting
    # square has 4 identities, 4 generators and 1 diagonal.
    assert by_name["term_category"].observed.startswith("morphisms and functors 2/4, 3/3, 9/")
    # Over Z/3 there are 3 laws on two points, so 27 stochastic models; over Z/4, 64.
    assert by_name["finite_limits"].observed == (
        "numbers of morphisms 2, 0, 1, 1, 4; 3, 0, 1, 1, 6; 1, 1, 0, 1"
    )
    assert by_name["coherent_formulas"].observed == "decisions yes, no, yes, no"
    assert "Z/3: models 27;" in by_name["inversion"].observed
    assert "Z/4: models 64;" in by_name["inversion"].observed
    # Twelve entries over two elements; four columns of A and two priors, each with two
    # laws on two points over Z/2.
    factorized_check = by_name["factorized_z2"]
    assert factorized_check.observed == (
        f"assignments {2**12}; stochastic models {2**6}; assignments on the wrong side 0; "
        f"reducts that are laws {2**6}; reducts equal to the written sum {2**6}"
    )
    for check in checks:
        assert check.passed, format_check(check)
        assert check.expected == check.observed
        assert check.statement and check.scope and check.observed
    assert all(isinstance(v, str) for c in checks for v in c.to_dict().values() if v is not True)


def test_enumeration_numbers_agree_with_counts_made_in_the_test(checks):
    by_id = {c.id: c for c in checks}
    assert by_id["coequalizer"].observed == (
        f"structures {3**2 * 3**3}; after a = b {3 * 3**3}; after f(a) = b {3 * 3 * 3**2}"
    )
    assert by_id["arch_z2"].observed == (
        f"assignments {2**3}; architecture models {2**3}; stochastic models {2 * 1}"
    )
    assert by_id["hard_coding"].observed.endswith("reducts isomorphic 32 of 32")
    assert "models by carrier size [0, 32, 0]" in by_id["hard_coding"].observed
    assert by_id["schema_models"].observed.startswith(
        "models per profile [1, 2, 4, 10, 1, 4, 1, 16]"
    )
    assert by_id["pushout"].observed == "models by carrier size [1, 8, 108]"
    assert _equivariant_total(1) == 1 and _equivariant_total(2) == 8
    assert by_id["fixed_unique"].observed.startswith(
        f"assignments {4**6}; models of the fixed theory 1"
    )
    fiber = by_id["eval_fiber"].observed
    assert fiber.startswith(
        "fiber over (1/1, 0/1) 7; fiber over (1/2, 1/2) 8; fiber over (0/1, 1/1) 7"
    )
    assert "stochastic 27" in fiber


def _equivariant_total(n):
    """Maps h between involutions s, t on n points with h(s(x)) = t(h(x)), summed over pairs."""
    points = list(product(range(n), repeat=n))
    invs = [t for t in points if all(t[t[i]] == i for i in range(n))]
    return sum(
        all(h[s[i]] == t[h[i]] for i in range(n)) for s in invs for t in invs for h in points
    )


def test_schema_check_counts_morphisms_independently(checks):
    observed = next(c for c in checks if c.id == "schema_models").observed
    counts = re.search(r"transformations per profile \[([\d, ]+)\]", observed)
    assert counts is not None
    values = [int(v) for v in counts.group(1).split(", ")]
    assert values[:4] == [_equivariant_total(n) for n in range(1, 5)]
    assert all(v > 0 for v in values)


def test_a_models_directory_without_models_is_refused(tmp_path):
    with pytest.raises(gnn_io.GnnError, match="no GNN model files"):
        build_ledger(tmp_path)


def test_fixed_unique_states_its_claim_status(checks):
    statement = next(c for c in checks if c.id == "fixed_unique").statement
    assert "cited" in statement and "instance-checked" in statement


def test_a_disagreement_or_a_failed_side_condition_fails_the_check():
    assert _record("a", "s", "c", "1", "1").passed
    assert not _record("a", "s", "c", "1", "2").passed
    assert not _record("a", "s", "c", "1", "1", side=False).passed


def test_check_reports_and_exit_codes():
    good = EnumerationCheck("g", "s", "c", "1", "1", True)
    bad = EnumerationCheck("b", "s", "c", "1", "2", False)
    assert format_check(good) == "PASS g: 1"
    assert format_check(bad) == "FAIL b\n  expected: 1\n  observed: 2"
    assert check_exit_code([good], 0) == 0
    assert check_exit_code([good, bad], 0) == 1
    assert check_exit_code([good], 1) == 1


# ---------------------------------------------------------------------------------------
# Pins and the ledger
# ---------------------------------------------------------------------------------------


def test_core_pin_uses_the_identity_of_the_running_reader():
    from gnn.model_record import gnn_identity

    assert pin_of("generalized-notation-notation") == {
        "distribution": "generalized-notation-notation",
        **gnn_identity(),
    }


def test_pins_match_the_revisions_in_pyproject():
    sources = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"][
        "sources"
    ]
    pins = read_pins()
    assert pins["gnn"]["commit"] == sources["generalized-notation-notation"]["rev"]
    assert pins["fep_formal"]["commit"] == sources["fep-formal"]["rev"]
    assert pins["gnn"]["distribution"] == "generalized-notation-notation"
    assert re.fullmatch(r"3\.\d+\.\d+", pins["python"]["version"])
    assert pins["fep_formal"]["version"] == "2.2.0"


def test_the_ledger_has_the_documented_shape_and_totals():
    ledger = build_ledger()
    assert list(sorted(ledger)) == [
        "enumeration",
        "factorized",
        "indexed",
        "models",
        "pins",
        "routed_composition",
        "schema_version",
        "slow",
        "totals",
    ]
    # The factorized files are reported beside the models and are not counted among them.
    assert [r["file"] for r in ledger["factorized"]] == [
        "factorized_posterior.md",
        "multi_agent_coordination.md",
        "tmaze_epistemic.md",
    ]
    assert ledger["totals"]["factorized_models"] == 3
    assert ledger["totals"]["factorized_stochastic_models"] == 3
    assert ledger["factorized"] == json.loads(
        json.dumps([factorized.record(p) for p in findings.factorized_paths()])
    )
    assert ledger["schema_version"] == LEDGER_SCHEMA_VERSION
    assert [m["file"] for m in ledger["models"]] == sorted(f"{n}.md" for n in NAMES)
    totals = ledger["totals"]
    assert totals["models"] == len(NAMES) and totals["enumeration_checks"] == 16
    assert totals["enumeration_passed"] == 16
    for key, _ in ARITHMETICS:
        rows = [next(r for r in m["results"] if r["key"] == key) for m in ledger["models"]]
        counts = totals["per_arithmetic"][key]
        assert counts["stochastic_models"] == sum(r["stochastic_model"] for r in rows)
        assert counts["stochastic_models"] + counts["stochastic_failures"] == len(rows)
        assert counts["action_outer_readings"] == sum(
            action_outer_fits(gnn_io.load(name).tensors) for name in NAMES
        )
    loaded = [declared_tensors(gnn_io.load(name)) for name in NAMES]
    exact_floats = sum(is_stochastic_by_hand(t, float, 1.0) for t in loaded)
    exact_rationals = sum(
        is_stochastic_by_hand(t, lambda x: Fraction(repr(float(x))), Fraction(1)) for t in loaded
    )
    assert totals["per_arithmetic"]["float64"]["stochastic_models"] == exact_floats
    assert totals["per_arithmetic"]["rationals"]["stochastic_models"] == exact_rationals


def test_the_ledger_holds_no_absolute_path_and_no_timestamp():
    text = repr(build_ledger())
    assert "/Volumes" not in text and str(ROOT) not in text and "/Users" not in text
    assert not re.search(r"\b20\d\d-\d\d-\d\d", text)


def test_the_ledger_can_be_built_from_another_directory(tmp_path):
    directory = tmp_path / "gnn_files"
    directory.mkdir()
    for name in ("markov_chain", "static_perception"):
        source = ROOT / "models" / f"{name}.md"
        (directory / source.name).write_bytes(source.read_bytes())
    (directory / "README.md").write_text("# not a model\n", encoding="utf-8")
    ledger = build_ledger(directory)
    assert [m["path"] for m in ledger["models"]] == [
        "gnn_files/markov_chain.md",
        "gnn_files/static_perception.md",
    ]
    assert ledger["totals"]["models"] == 2


def test_slow_enumeration_checks_pass_and_are_in_the_slow_tier():
    checks = slow_enumeration_checks()
    assert [c.id for c in checks] == ["factorized_inversion_slow"]
    check = checks[0]
    assert check.tier == "slow"
    assert check.passed and check.expected == check.observed
    assert check.observed == (
        "models 729; cases 1458; invertible and preserved 972; not invertible and failed "
        "486; marginals agreeing 1458"
    )


def test_enumeration_checks_are_all_in_the_standard_tier():
    assert {c.tier for c in enumeration_checks()} == {"standard"}


def test_write_and_read_slow_checks_round_trip_and_detect_staleness(tmp_path):
    path = tmp_path / "slow-checks.json"
    assert read_slow_checks(path) is None
    written = write_slow_checks(path)
    assert [c.id for c in written] == ["factorized_inversion_slow"]
    record = read_slow_checks(path)
    assert record["source_sha256"] == inversion_source_sha256()
    assert record["checks"] == [c.to_dict() for c in written]
    path.write_text(
        json.dumps({**record, "source_sha256": "not-the-real-digest"}), encoding="utf-8"
    )
    assert read_slow_checks(path)["source_sha256"] != inversion_source_sha256()


def test_the_committed_slow_checks_are_fresh_and_match_the_persisted_source():
    from categorical_gnn.analysis import SLOW_CHECKS_PATH

    record = read_slow_checks(SLOW_CHECKS_PATH)
    assert record is not None
    assert record["source_sha256"] == inversion_source_sha256()
    assert all(c["passed"] for c in record["checks"])


def test_pins_of_other_distributions_are_reported_honestly():
    absent = pin_of("no-such-distribution")
    assert absent == {"distribution": "no-such-distribution", "version": None, "commit": None}
    from_index = pin_of("pytest")
    assert from_index["version"] and from_index["commit"] is None
