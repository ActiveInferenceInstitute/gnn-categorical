"""Compute every result the manuscript reports, from the repository models.

Two kinds of result are produced, and the claim status of each is stated in its record.

``analyze_model`` reads one GNN file and reports structural counts, the sizes of the
architecture, stochastic and fixed theories over three arithmetics, whether the authored
tensors are a set-model of each theory, and the predicted outcome law of the evaluation
reduct. These are exact computations on one finite model: "instance-checked".

``enumeration_checks`` runs small exhaustive checks of the constructions that the
package borrows from arXiv:2604.15100. Each record states its scope, the value computed
independently of the construction under test (``expected``), the value the construction
gives (``observed``) and whether they agree. An enumeration on small carriers is
instance-checked. It is not a proof of the theorem it illustrates, which is "cited".

``build_ledger`` collects both into one JSON-serializable dictionary. It holds no
timestamp and no absolute path, so two builds in one environment are byte-identical.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from importlib import metadata
from itertools import product
from pathlib import Path
from typing import Any

from . import cartesian, coherent, gnn_io, inversion, syntactic
from .arithmetic import OVERFLOW, Arithmetic, decimal_rationals, float64, grid, modular
from .category import (
    Arrow,
    Presentation,
    enumerate_instances,
    natural_transformations,
)
from .category import Path as CatPath
from .generative import (
    OUTCOME,
    GenerativeTheories,
    Parameter,
    Shape,
    ShapeError,
    exact,
    shape_of,
)
from .hardcode import hard_code
from .logic import (
    TOP,
    App,
    Eq,
    Operation,
    Predicate,
    Sequent,
    Signature,
    Theory,
    Var,
    constant,
    fragment,
)
from .morphisms import impose_equation, pushout
from .schema import instance_to_model, schema_theory
from .structures import (
    Element,
    Structure,
    enumerate_models,
    enumerate_structures,
    homomorphisms,
    isomorphic,
    isomorphisms,
    operation_table,
)

LEDGER_SCHEMA_VERSION = 8
EXCLUDED_FILES = frozenset({"README.md", "AGENTS.md"})
REPOSITORY_ROOT = gnn_io.MODELS.parent
SLOW_CHECKS_PATH = Path(__file__).with_name("data") / "slow-checks.json"

ARITHMETICS: tuple[tuple[str, Callable[[], Arithmetic]], ...] = (
    ("float64", float64),
    ("float64_tol", lambda: float64(1e-6)),
    ("rationals", decimal_rationals),
)
"""The arithmetics every model is checked over, in report order, with a stable key."""

PINNED_DISTRIBUTIONS = (
    ("gnn", "generalized-notation-notation"),
    ("fep_formal", "fep-formal"),
)


# ---------------------------------------------------------------------------------------
# Per-model analysis
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Failure:
    """A sequent that fails in the authored model, with the first counterexample found."""

    sequent: str
    witness: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Evaluation:
    """The evaluation reduct of the authored model: its predicted outcome law.

    ``law`` lists the predicted probability of each outcome, in outcome order, rendered
    exactly: ``p/q`` for a rational and ``repr`` for a float. ``unpreserved`` names the
    translated source sequents of the outcome-law theory that fail in the authored model.
    """

    law: tuple[str, ...]
    law_is_model: bool
    unpreserved: tuple[str, ...]


@dataclass(frozen=True)
class ArithmeticResult:
    """The three theories of one shape over one arithmetic, tested on the authored model."""

    key: str
    name: str
    logic: str
    architecture_sequents: int
    stochastic_sequents: int
    fixed_sequents: int
    architecture_model: bool
    stochastic_model: bool
    fixing_holds: bool
    fixed_model: bool
    failing: tuple[Failure, ...]
    evaluation: Evaluation | None


@dataclass(frozen=True)
class ShapeInfo:
    """Index-set sizes, tensor names and the dimension of the architecture."""

    sizes: dict[str, int]
    tensors: tuple[str, ...]
    axes: dict[str, tuple[str, ...]]
    entry_count: int


@dataclass(frozen=True)
class ModelAnalysis:
    """Everything the manuscript reports about one GNN model.

    ``results`` reads a three-axis ``B`` in the order its ``ModelParameters`` declares,
    moved into GNN's canonical ``[next][previous][action]`` order, or in that canonical
    order when none is declared. ``action_outer`` repeats the stochastic check with the
    stored literal read as ``[action][next][previous]``, and is ``None`` for a model
    without a three-axis ``B``. ``action_outer_error`` explains a reading that does not
    fit the shape.
    """

    name: str
    file: str
    path: str
    sha256: str
    section: str
    variables: int
    directed: int
    undirected: int
    schema_objects: int
    schema_arrows: int
    schema_sorts: int
    schema_operations: int
    schema_sequents: int
    schema_fragment: str
    shape: ShapeInfo
    results: tuple[ArithmeticResult, ...]
    action_outer: tuple[ArithmeticResult, ...] | None
    action_outer_error: str | None
    dropped_tensors: tuple[str, ...] = ()
    partial: bool = False

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable view."""
        return _jsonable(asdict(self))

    def result(self, key: str) -> ArithmeticResult:
        """The declared-reading result for an arithmetic key."""
        for item in self.results:
            if item.key == key:
                return item
        raise KeyError(key)


@dataclass(frozen=True)
class EnumerationCheck:
    """One exhaustive instance check.

    ``expected`` is computed without the construction under test and ``observed`` with
    it. ``passed`` records that the two agree and that any side condition held.
    ``tier`` is ``"standard"`` for the checks the gate always runs in a few seconds, or
    ``"slow"`` for a check opt into with ``categorical-gnn check --slow``.
    """

    id: str
    statement: str
    scope: str
    expected: str
    observed: str
    passed: bool
    tier: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable view."""
        return _jsonable(asdict(self))


def render_element(value: Element) -> str:
    """Render an arithmetic value exactly: ``p/q`` for a rational, ``repr`` otherwise."""
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    return repr(value)


def render_failure(sequent: Sequent, witness: Mapping[Var, Element]) -> Failure:
    """Render a counterexample as ``name at var=index, ...``."""
    pairs = tuple(f"{var.name}={witness[var]}" for var in sequent.context)
    text = f"{sequent.name} at {', '.join(pairs)}" if pairs else sequent.name
    return Failure(sequent.name, pairs, text)


def _has_three_axis_b(model: gnn_io.GnnModel) -> bool:
    stored = model.tensors.get("B")
    return stored is not None and isinstance(stored[0][0], tuple)


def _evaluation(theories: GenerativeTheories, authored: Structure) -> Evaluation | None:
    names = {p.name for p in theories.shape.parameters}
    if not {"A", "D"} <= names:
        return None
    law = theories.evaluation.reduct(authored)
    outcomes = theories.shape.indices(OUTCOME)
    return Evaluation(
        law=tuple(render_element(law.apply("p", (o,))) for o in outcomes),
        law_is_model=law.is_model(theories.outcome_laws),
        unpreserved=tuple(s.name for s in theories.evaluation.unpreserved(authored)),
    )


def check_arithmetic(key: str, arithmetic: Arithmetic, model: gnn_io.GnnModel) -> ArithmeticResult:
    """Check the authored tensors of a model against the three theories over an arithmetic.

    A three-axis ``B`` is read in the order ``ModelParameters`` declares, moved into the
    canonical ``[next][previous][action]`` order the theories use.
    """
    tensors = gnn_io.declared_reading(model).tensors
    shape = shape_of(tensors)
    theories = GenerativeTheories(shape, arithmetic)
    authored = theories.model(tensors)
    fixed = theories.fixed(tensors)
    fixed_failures = authored.violations(fixed)
    return ArithmeticResult(
        key=key,
        name=arithmetic.name,
        logic=arithmetic.logic,
        architecture_sequents=len(theories.architecture.sequents),
        stochastic_sequents=len(theories.stochastic.sequents),
        fixed_sequents=len(fixed.sequents),
        architecture_model=authored.is_model(theories.architecture),
        stochastic_model=authored.is_model(theories.stochastic),
        fixing_holds=not any(s.name.startswith("fix:") for s, _ in fixed_failures),
        fixed_model=not fixed_failures,
        failing=tuple(render_failure(s, w) for s, w in authored.violations(theories.stochastic)),
        evaluation=_evaluation(theories, authored),
    )


def _results(model: gnn_io.GnnModel) -> tuple[ArithmeticResult, ...]:
    return tuple(check_arithmetic(key, make(), model) for key, make in ARITHMETICS)


def _display_path(path: Path, root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return f"{resolved.parent.name}/{resolved.name}"


def analyze_model(model: gnn_io.GnnModel, *, root: Path | None = None) -> ModelAnalysis:
    """Analyze one parsed GNN model. ``root`` is the base of the reported relative path."""
    declared = gnn_io.declared_reading(model)
    shape = shape_of(declared.tensors)
    schema = schema_theory(gnn_io.connection_schema(model))
    outer: tuple[ArithmeticResult, ...] | None = None
    outer_error: str | None = None
    if _has_three_axis_b(model):
        try:
            outer = _results(gnn_io.action_outer(model))
        except (ShapeError, gnn_io.GnnError) as error:
            outer_error = str(error)
    kinds = Counter(kind for _, kind, _ in model.connections)
    return ModelAnalysis(
        name=model.name,
        file=model.path.name,
        path=_display_path(model.path, REPOSITORY_ROOT if root is None else root),
        sha256=model.sha256,
        section=model.section,
        variables=len(model.variables),
        directed=kinds[">"],
        undirected=kinds["-"],
        schema_objects=len(gnn_io.connection_schema(model).objects),
        schema_arrows=len(gnn_io.connection_schema(model).arrows),
        schema_sorts=len(schema.signature.sorts),
        schema_operations=len(schema.signature.operations),
        schema_sequents=len(schema.sequents),
        schema_fragment=fragment(schema),
        shape=ShapeInfo(
            sizes=dict(shape.sizes),
            tensors=tuple(p.name for p in shape.parameters),
            axes={p.name: p.axes for p in shape.parameters},
            entry_count=shape.entry_count,
        ),
        results=_results(declared),
        action_outer=outer,
        action_outer_error=outer_error,
        dropped_tensors=model.dropped_tensors,
        partial=bool(model.dropped_tensors),
    )


def model_paths(models_dir: Path | None = None) -> list[Path]:
    """The GNN files of a directory, sorted by name, without README.md and AGENTS.md."""
    directory = gnn_io.default_models_dir() if models_dir is None else models_dir
    return sorted(p for p in directory.glob("*.md") if p.name not in EXCLUDED_FILES)


# ---------------------------------------------------------------------------------------
# Exhaustive enumeration checks
# ---------------------------------------------------------------------------------------


def _record(
    id_: str,
    statement: str,
    scope: str,
    expected: str,
    observed: str,
    *,
    side: bool = True,
    tier: str = "standard",
) -> EnumerationCheck:
    return EnumerationCheck(
        id_, statement, scope, expected, observed, side and expected == observed, tier
    )


def _join(values: Any) -> str:
    return ", ".join(str(v) for v in values)


def _tables(structure: Structure, names: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(tuple(sorted(operation_table(structure, n).items(), key=repr)) for n in names)


def _check_schema_models() -> EnumerationCheck:
    """Theorem 3.1 on sets: instances are models, natural transformations are homomorphisms."""
    involution = Presentation(
        "Involution", ("X",), (Arrow("t", "X", "X"),), ((CatPath("X", ("t", "t")), CatPath("X")),)
    )
    digraph = Presentation("Graph", ("E", "V"), (Arrow("src", "E", "V"), Arrow("tgt", "E", "V")))
    profiles: list[tuple[Presentation, dict[str, tuple[Element, ...]], int]] = []
    for n in range(1, 5):
        # Count the maps t with t(t(x)) = x directly, without the schema machinery.
        count = sum(all(t[t[i]] == i for i in range(n)) for t in product(range(n), repeat=n))
        profiles.append((involution, {"X": tuple(range(n))}, count))
    for e, v in product((1, 2), repeat=2):
        profiles.append(
            (digraph, {"E": tuple(f"e{i}" for i in range(e)), "V": tuple(range(v))}, v ** (2 * e))
        )
    expected_counts: list[int] = []
    model_counts: list[int] = []
    expected_homs: list[int] = []
    observed_homs: list[int] = []
    pairs = agree = 0
    bijection = True
    for presentation, sets, count in profiles:
        theory = schema_theory(presentation)
        instances = list(enumerate_instances(presentation, sets))
        models = list(enumerate_models(theory, sets))
        names = tuple(a.name for a in presentation.arrows)
        as_models = {_tables(instance_to_model(i), names) for i in instances}
        bijection &= as_models == {_tables(m, names) for m in models}
        bijection &= len(instances) == len(models) == len(as_models)
        expected_counts.append(count)
        model_counts.append(len(models))
        expected_homs.append(_direct_morphism_count(presentation, sets))
        structures = [instance_to_model(i) for i in instances]
        total = 0
        for source, source_model in zip(instances, structures, strict=True):
            for target, target_model in zip(instances, structures, strict=True):
                natural = sorted(map(repr, natural_transformations(source, target)))
                homs = sorted(map(repr, homomorphisms(source_model, target_model)))
                pairs += 1
                agree += natural == homs
                total += len(natural)
        observed_homs.append(total)
    return _record(
        "schema_models",
        "For a functorial schema, instances correspond to models of its theory, and natural "
        "transformations to model homomorphisms (Theorem 3.1, cited; instance-checked here).",
        "Involution schema on carriers of 1 to 4 points; directed-graph schema with 1 or 2 "
        "edges and 1 or 2 vertices; every ordered pair of instances.",
        f"models per profile [{_join(expected_counts)}]; transformations equal homomorphisms "
        f"on {pairs} of {pairs} pairs; transformations per profile [{_join(expected_homs)}]",
        f"models per profile [{_join(model_counts)}]; transformations equal homomorphisms "
        f"on {agree} of {pairs} pairs; transformations per profile [{_join(observed_homs)}]",
        side=bijection,
    )


def _direct_morphism_count(presentation: Presentation, sets: dict[str, tuple[Element, ...]]) -> int:
    """Count the morphisms between all ordered pairs of instances by plain loops.

    Covers the two schemas of ``_check_schema_models``: a map between instances is a
    family of maps between the carriers that commutes with every arrow. No schema or
    structure machinery is used.
    """
    if presentation.name == "Involution":
        n = len(sets["X"])
        points = list(product(range(n), repeat=n))
        involutions = [t for t in points if all(t[t[i]] == i for i in range(n))]
        return sum(
            all(h[s[i]] == t[h[i]] for i in range(n))
            for s in involutions
            for t in involutions
            for h in points
        )
    edges, vertices = len(sets["E"]), len(sets["V"])
    ends = list(product(range(vertices), repeat=edges))
    graphs = list(product(ends, ends))
    edge_maps = list(product(range(edges), repeat=edges))
    vertex_maps = list(product(range(vertices), repeat=vertices))
    return sum(
        all(hv[src[i]] == src2[he[i]] and hv[tgt[i]] == tgt2[he[i]] for i in range(edges))
        for src, tgt in graphs
        for src2, tgt2 in graphs
        for he in edge_maps
        for hv in vertex_maps
    )


UNARY = Signature(("X",), (Operation("f", ("X",), "X"),), (Predicate("P", ("X",)),))


def _check_hard_coding() -> EnumerationCheck:
    """Every model of a hard coding contains the structure it presents, up to isomorphism."""
    elements = ("a", "b")
    structures = list(enumerate_structures(UNARY, {"X": elements}))
    sizes = (1, 2, 3)
    found = dict.fromkeys(sizes, 0)
    iso = 0
    for structure in structures:
        theory = hard_code(structure, "H")
        for n in sizes:
            for model in enumerate_models(theory, {"X": tuple(range(n))}):
                found[n] += 1
                iso += isomorphic(model.reduct(UNARY), structure)
    # A model of the hard coding sends the constants of the two elements to distinct
    # points that exhaust the carrier, so it exists exactly when the carrier has two
    # points, and then in as many ways as there are bijections of the two elements.
    expected = [len(structures) * (math.factorial(len(elements)) if n == 2 else 0) for n in sizes]
    return _record(
        "hard_coding",
        "Every model of the hard coding of a finite structure has a reduct isomorphic to that "
        "structure (Theorem 3.7, cited; instance-checked here for the presentation in "
        "hardcode.py).",
        f"All {len(structures)} structures on a 2-element carrier of one unary operation and one "
        "unary predicate; models of each hard coding on carriers of 1 to 3 points.",
        f"models by carrier size [{_join(expected)}]; reducts isomorphic {sum(expected)} of "
        f"{sum(expected)}",
        f"models by carrier size [{_join(found.values())}]; reducts isomorphic {iso} of "
        f"{sum(found.values())}",
    )


def _check_coequalizer() -> EnumerationCheck:
    """Identifying two closed terms keeps exactly the models in which they agree."""
    signature = Signature(
        ("X",),
        (Operation("a", (), "X"), Operation("b", (), "X"), Operation("f", ("X",), "X")),
    )
    base = Theory("T0", signature)
    a, b = constant("a"), constant("b")
    f_of_a = App("f", (a,))
    carriers = {"X": (0, 1, 2)}
    points = range(3)
    tables = list(product(points, repeat=3))
    expected = [
        len(points) ** 2 * len(tables),
        sum(1 for x, y, _t in product(points, points, tables) if x == y),
        sum(1 for x, y, t in product(points, points, tables) if t[x] == y),
    ]
    observed = [
        sum(1 for _ in enumerate_models(base, carriers)),
        sum(1 for _ in enumerate_models(impose_equation(base, a, b), carriers)),
        sum(1 for _ in enumerate_models(impose_equation(base, f_of_a, b), carriers)),
    ]
    return _record(
        "coequalizer",
        "Identifying two closed terms keeps the models in which they denote the same element "
        "(the coequalizer step of Theorem 4.14, presentation only).",
        "Signature of two constants and one unary operation on a 3-point carrier; the equations "
        "a = b and f(a) = b.",
        f"structures {expected[0]}; after a = b {expected[1]}; after f(a) = b {expected[2]}",
        f"structures {observed[0]}; after a = b {observed[1]}; after f(a) = b {observed[2]}",
    )


def _check_coequalizer_morphisms() -> EnumerationCheck:
    """Homomorphisms of coequalizer models are the homomorphisms of the base structures."""
    signature = Signature(
        ("X",), (Operation("a", (), "X"), Operation("b", (), "X"), Operation("f", ("X",), "X"))
    )
    base = Theory("T0", signature)
    a, b = constant("a"), constant("b")
    quotient = impose_equation(base, a, b)
    carriers = {"X": (0, 1, 2)}
    models = list(enumerate_models(quotient, carriers))
    expected = sum(
        len(list(homomorphisms(source.reduct(base.signature), target.reduct(base.signature))))
        for source in models
        for target in models
    )
    observed = sum(
        len(list(homomorphisms(source, target))) for source in models for target in models
    )
    return _record(
        "coequalizer_morphisms",
        "A homomorphism between two models of the coequalizer presentation is exactly a "
        "homomorphism between them as structures of the base theory: imposing an equation adds "
        "no symbol, so it is a full subcategory of the base theory's models.",
        f"The {len(models)} models of the base theory with a = b on a 3-point carrier, every "
        "ordered pair.",
        f"homomorphisms between the {len(models)} models, counted both ways: {expected}",
        f"homomorphisms between the {len(models)} models, counted both ways: {observed}",
    )


def _check_pushout() -> EnumerationCheck:
    """Models of a pushout are pairs of models with the same reduct to the shared theory."""
    _, left, right, glued = _pushout_example()
    expected: list[int] = []
    observed: list[int] = []
    for n in (1, 2, 3):
        carriers = {"X": tuple(range(n))}
        over_left = Counter(m.apply("a", ()) for m in enumerate_models(left, carriers))
        over_right = Counter(m.apply("a", ()) for m in enumerate_models(right, carriers))
        expected.append(sum(over_left[k] * over_right[k] for k in over_left))
        observed.append(sum(1 for _ in enumerate_models(glued, carriers)))
    return _record(
        "pushout",
        "The pushout presentation has as models the pairs of models that agree on the shared "
        "theory (amalgamation).",
        "Shared theory: one constant. Left: an involution f. Right: an operation g fixing the "
        "constant. Carriers of 1 to 3 points.",
        f"models by carrier size [{_join(expected)}]",
        f"models by carrier size [{_join(observed)}]",
    )


def _pushout_example() -> tuple[Theory, Theory, Theory, Theory]:
    """The shared, left, right and glued theories used by the pushout checks."""
    x = Var("x", "X")
    shared = Theory("S", Signature(("X",), (Operation("a", (), "X"),)))
    f = Operation("f", ("X",), "X")
    g = Operation("g", ("X",), "X")
    a = constant("a")
    left = shared.extend(
        "L",
        operations=[f],
        sequents=[Sequent((x,), TOP, Eq(App("f", (App("f", (x,)),)), x), "involutive")],
    )
    right = shared.extend(
        "R", operations=[g], sequents=[Sequent((), TOP, Eq(App("g", (a,)), a), "fixes-a")]
    )
    glued = pushout("P", left, right, shared)
    return shared, left, right, glued


def _check_pushout_morphisms() -> EnumerationCheck:
    """A homomorphism of pushout models is a pair of reduct homomorphisms agreeing on one reduct."""
    _, left, right, glued = _pushout_example()
    carriers = {"X": (0, 1)}
    models = list(enumerate_models(glued, carriers))
    expected = observed = 0
    for source in models:
        for target in models:
            expected += len(list(homomorphisms(source, target)))
            left_homs = homomorphisms(source.reduct(left.signature), target.reduct(left.signature))
            right_homs = list(
                homomorphisms(source.reduct(right.signature), target.reduct(right.signature))
            )
            observed += sum(1 for hl in left_homs for hr in right_homs if hl["X"] == hr["X"])
    return _record(
        "pushout_morphisms",
        "A homomorphism of two models of the pushout presentation is a pair of homomorphisms "
        "of their left and right reducts that agree on the map of the shared reduct "
        "(amalgamation of homomorphisms, not only of models).",
        f"The {len(models)} models of the glued presentation on a 2-point carrier, every "
        "ordered pair.",
        f"homomorphisms between the {len(models)} glued models, counted both ways: {expected}",
        f"homomorphisms between the {len(models)} glued models, counted both ways: {observed}",
    )


def _check_pushout_transport() -> EnumerationCheck:
    """A left and right model with only isomorphic shared reducts amalgamate after transport."""
    _, left, right, glued = _pushout_example()
    carriers = {"X": (0, 1)}
    swap: dict[Element, Element] = {0: 1, 1: 0}
    m = Structure(left.signature, carriers, {"a": lambda _: 0, "f": lambda args: swap[args[0]]}, {})
    n = Structure(right.signature, carriers, {"a": lambda _: 1, "g": lambda _: 1}, {})
    transported = Structure(
        right.signature,
        carriers,
        {
            "a": lambda _: swap[n.apply("a", ())],
            "g": lambda args: swap[n.apply("g", (swap[args[0]],))],
        },
        {},
    )
    amalgam = m.expand(glued.signature, operations={"g": transported.operations["g"]})
    facts = {
        "m is a model of left": m.is_model(left),
        "n is a model of right": n.is_model(right),
        "m and n disagree on the shared reduct": m.apply("a", ()) != n.apply("a", ()),
        "the transported model is isomorphic to n": next(isomorphisms(n, transported), None)
        is not None,
        "the transported model agrees with m on the shared reduct": m.apply("a", ())
        == transported.apply("a", ()),
        "the amalgam of m and the transported model is a model of the pushout": amalgam.is_model(
            glued
        ),
    }
    expected = "; ".join(f"{name}: True" for name in facts)
    observed = "; ".join(f"{name}: {value}" for name, value in facts.items())
    return _record(
        "pushout_transport",
        "A left model and a right model whose reducts to the shared theory are only "
        "isomorphic, not equal, still amalgamate into a model of the pushout after "
        "transporting the right model along that isomorphism.",
        "Left model a = 0 with f the swap of a 2-point carrier; right model a = 1 with g "
        "constant at 1; transported along the swap of the carrier.",
        expected,
        observed,
    )


def _check_architecture_z2() -> EnumerationCheck:
    """Architecture models are all tensor assignments; the stochastic theory selects some."""
    tensors = {"A": ((1.0,), (0.0,)), "D": (1.0,)}
    theories = GenerativeTheories(shape_of(tensors), exact(modular(2)))
    assignments = list(theories.enumerate_architecture())
    models = [theories.model(t) for t in assignments]
    arch = sum(m.is_model(theories.architecture) for m in models)
    stoch = sum(m.is_model(theories.stochastic) for m in models)
    cells = list(product(range(2), repeat=theories.shape.entry_count))
    expected_stoch = sum(1 for a0, a1, d in cells if (a0 + a1) % 2 == 1 and d % 2 == 1)
    return _record(
        "arch_z2",
        "Over Z/2 the models of the architecture theory are all assignments to the tensor "
        "entries, and the stochastic theory keeps those whose columns sum to one.",
        "Shape with 2 outcomes, 1 state, tensors A and D, over the integers modulo 2.",
        f"assignments {len(cells)}; architecture models {len(cells)}; stochastic models "
        f"{expected_stoch}",
        f"assignments {len(assignments)}; architecture models {arch}; stochastic models {stoch}",
    )


COIN = {"A": ((1.0, 0.5), (0.0, 0.5)), "D": (0.5, 0.5)}
LAWS = ((Fraction(1), Fraction(0)), (Fraction(1, 2), Fraction(1, 2)), (Fraction(0), Fraction(1)))


def _grid_add(a: Any, b: Any) -> Any:
    if OVERFLOW in (a, b):
        return OVERFLOW
    return a + b if a + b <= 1 else OVERFLOW


def _grid_mul(a: Any, b: Any) -> Any:
    """Product on the grid. Callers pass grid points only: an overflow entry is screened out."""
    value = a * b
    return value if value.denominator in (1, 2) else OVERFLOW


def _independent_coin(tensors: Mapping[str, Any]) -> tuple[bool, tuple[Any, ...] | None]:
    """Stochastic test and predicted law of a 2 by 2 assignment, without the theories."""
    columns = [(tensors["A"][0][s], tensors["A"][1][s]) for s in range(2)]
    entries = [*(v for c in columns for v in c), *tensors["D"]]
    ok = OVERFLOW not in entries
    ok = ok and all(_grid_add(*c) == 1 for c in columns) and _grid_add(*tensors["D"]) == 1
    if not ok:
        return False, None
    law = tuple(
        _grid_add(
            _grid_mul(tensors["A"][o][0], tensors["D"][0]),
            _grid_mul(tensors["A"][o][1], tensors["D"][1]),
        )
        for o in range(2)
    )
    return True, law


def _check_fixed_unique(
    theories: GenerativeTheories, assignments: list[dict[str, Any]], models: list[Structure]
) -> EnumerationCheck:
    target = {name: _fractions(value) for name, value in COIN.items()}
    fixed = theories.fixed(target)
    matches = [t for t, m in zip(assignments, models, strict=True) if m.is_model(fixed)]
    total = len(theories.base.elements("R")) ** theories.shape.entry_count
    authored = "is the authored one" if matches == [target] else "is not the authored one"
    return _record(
        "fixed_unique",
        "The fixed theory of a generative model has the authored tensors as its only model "
        "among all assignments (weight fixing, Theorem 4.14, cited; instance-checked here).",
        "Two outcomes, two states, tensors A and D, over the 4-element grid arithmetic "
        "{0, 1/2, 1, overflow}; the authored model is the coin model.",
        f"assignments {total}; models of the fixed theory 1; the model is the authored one",
        f"assignments {len(assignments)}; models of the fixed theory {len(matches)}; the model "
        f"{authored}",
    )


def _fractions(value: Any) -> Any:
    if isinstance(value, tuple):
        return tuple(_fractions(v) for v in value)
    return Fraction(repr(float(value)))


def _check_eval_fiber(
    theories: GenerativeTheories, assignments: list[dict[str, Any]], models: list[Structure]
) -> EnumerationCheck:
    outcomes = theories.shape.indices(OUTCOME)
    observed_fibers: Counter[tuple[Any, ...]] = Counter()
    stochastic = valid = 0
    expected_fibers: Counter[tuple[Any, ...]] = Counter()
    expected_stochastic = expected_valid = 0
    for tensors, model in zip(assignments, models, strict=True):
        if model.is_model(theories.stochastic):
            stochastic += 1
            law = theories.evaluation.reduct(model)
            observed_fibers[tuple(law.apply("p", (o,)) for o in outcomes)] += 1
            valid += law.is_model(theories.outcome_laws)
        ok, predicted = _independent_coin(tensors)
        if ok and predicted is not None:
            expected_stochastic += 1
            expected_fibers[predicted] += 1
            expected_valid += all(v != OVERFLOW for v in predicted) and _grid_add(*predicted) == 1

    def text(fibers: Counter[tuple[Any, ...]], total: int, good: int) -> str:
        parts = [f"fiber over {_law(law)} {fibers[law]}" for law in LAWS]
        return "; ".join([*parts, f"stochastic {total}", f"valid predicted law {good}"])

    return _record(
        "eval_fiber",
        "The models whose evaluation reduct is a given outcome law form its fiber; "
        "training is a search for a model in the fiber over the data (Section 4, analogy).",
        "Two outcomes, two states, tensors A and D, over the 4-element grid arithmetic; every "
        "stochastic assignment is classified by its predicted outcome law.",
        text(expected_fibers, expected_stochastic, expected_valid),
        text(observed_fibers, stochastic, valid),
    )


def _law(law: tuple[Fraction, ...]) -> str:
    return "(" + ", ".join(render_element(v) for v in law) + ")"


def _check_factorized_z2() -> EnumerationCheck:
    """A shape with two state factors: stochastic models and their evaluation reducts."""
    shape = Shape(
        {"O": 2, "S_a": 2, "S_b": 2},
        (
            Parameter("A", ("O", "S_a", "S_b"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("D_b", ("S_b",), 0),
        ),
    )
    theories = GenerativeTheories(shape, exact(modular(2)))
    translation = theories.evaluation_of("A")
    laws = theories.outcome_laws_on("O")
    outcomes = shape.indices("O")
    total = stochastic = lawful = agreeing = misplaced = 0
    for tensors in theories.enumerate_architecture():
        total += 1
        model = theories.model(tensors)
        a, d_a, d_b = tensors["A"], tensors["D_a"], tensors["D_b"]
        # Decided here from the entries alone: every column of A and both priors sum to
        # an odd number.
        columns = all((a[0][s][t] + a[1][s][t]) % 2 == 1 for s in range(2) for t in range(2))
        expected_member = columns and sum(d_a) % 2 == 1 and sum(d_b) % 2 == 1
        member = model.is_model(theories.stochastic)
        misplaced += member != expected_member
        if not member:
            continue
        stochastic += 1
        reduct = translation.reduct(model)
        lawful += reduct.is_model(laws)
        written = [
            sum(a[o][s][t] * d_a[s] * d_b[t] for s in range(2) for t in range(2)) % 2
            for o in range(2)
        ]
        agreeing += [reduct.apply("p", (o,)) for o in outcomes] == written
    # Twelve entries over two elements. A column is a law when its two entries sum to an
    # odd number: two choices for each of the four columns of A and for each prior.
    cells = 2**shape.entry_count
    expected = 2**4 * 2 * 2
    return _record(
        "factorized_z2",
        "For a shape with two state factors, the models of the stochastic theory over Z/2 are "
        "the assignments whose columns sum to one, and the evaluation reduct of each is a law "
        "equal to the sum over joint states written out.",
        "Two outcomes, two state factors of two states each, tensors A, D_a and D_b, over the "
        "integers modulo 2.",
        f"assignments {cells}; stochastic models {expected}; assignments on the wrong side 0; "
        f"reducts that are laws {expected}; reducts equal to the written sum {expected}",
        f"assignments {total}; stochastic models {stochastic}; assignments on the wrong side "
        f"{misplaced}; reducts that are laws {lawful}; reducts equal to the written sum {agreeing}",
    )


def _check_term_category() -> EnumerationCheck:
    """Functors out of the term category of a schema theory against its models."""
    involution = Presentation(
        "Involution", ("X",), (Arrow("t", "X", "X"),), ((CatPath("X", ("t", "t")), CatPath("X")),)
    )
    cube_root = Presentation(
        "Order3", ("X",), (Arrow("t", "X", "X"),), ((CatPath("X", ("t", "t", "t")), CatPath("X")),)
    )
    square = Presentation(
        "Square",
        ("A", "B", "C", "D"),
        (Arrow("f", "A", "B"), Arrow("g", "B", "D"), Arrow("h", "A", "C"), Arrow("k", "C", "D")),
        ((CatPath("A", ("f", "g")), CatPath("A", ("h", "k"))),),
    )
    three = tuple(range(3))
    maps3 = list(product(three, repeat=3))
    maps2 = list(product(range(2), repeat=2))
    # Counted here with plain loops: maps with t(t(x)) = x, maps with t(t(t(x))) = x, and
    # quadruples of maps on two points with g(f(x)) = k(h(x)).
    expected = [
        (2, sum(all(t[t[x]] == x for x in three) for t in maps3)),
        (3, sum(all(t[t[t[x]]] == x for x in three) for t in maps3)),
        (
            9,
            sum(
                all(g[f[x]] == k[h[x]] for x in range(2)) for f, g, h, k in product(maps2, repeat=4)
            ),
        ),
    ]
    cases: list[tuple[Presentation, dict[str, tuple[Element, ...]]]] = [
        (involution, {"X": three}),
        (cube_root, {"X": three}),
        (square, {name: (0, 1) for name in "ABCD"}),
    ]
    observed = []
    same = True
    for presentation, sets in cases:
        result = syntactic.match_models(presentation, sets)
        observed.append((result["morphisms"], result["functors"]))
        same = same and bool(result["same"]) and result["functors"] == result["models"]
    return _record(
        "term_category",
        "The functors from the term category of a schema theory to finite sets are the models "
        "of the theory (Theorem 3.1, cited; instance-checked here on the part of the syntactic "
        "category with one-variable contexts and term-defined morphisms).",
        "An involution and a map of order three on three points, and a commuting square on "
        "two-point sets; the term category is built from paths and equations.",
        "morphisms and functors " + _join(f"{m}/{n}" for m, n in expected),
        "morphisms and functors " + _join(f"{m}/{n}" for m, n in observed),
        side=same,
    )


def _check_finite_limits() -> EnumerationCheck:
    """Products and equalizers in the finite-limit part of a syntactic category."""
    # Counted by hand from the presentations. For the involution: the terms in one
    # variable are x and t(x), so 2 maps from the plain object to itself; a map into the
    # object of fixed points needs a term with t(u) = u and neither qualifies, so 0; the
    # object of fixed points has one element, so 1 map out of it and 1 to itself; two
    # variables give 4 terms, so 4 maps from the square of the plain object to it. For a
    # map of order three the same counts are 3, 0, 1, 1 and 6. For the commuting square:
    # 1 map from A to itself, 1 from A to B (the term f), 0 from B to A, and 1 from A to
    # the pullback object, the pair (f, h).
    expected = ["2, 0, 1, 1, 4", "3, 0, 1, 1, 6", "1, 1, 0, 1"]
    observed, passed, cases = [], True, []
    for presentation, family, models in cartesian.examples():
        cart = cartesian.Cartesian(presentation)
        result = cartesian.check(presentation, family, models)
        passed = passed and bool(result["passed"])
        cases.append(result)
        if presentation.name == "Square":
            a, b, pullback = family[0], family[1], family[4]
            pairs = [(a, a), (a, b), (b, a), (a, pullback)]
        else:
            plain, fixed, squared = family[0], family[1], family[2]
            pairs = [
                (plain, plain),
                (plain, fixed),
                (fixed, plain),
                (fixed, fixed),
                (squared, plain),
            ]
        observed.append(", ".join(str(len(cart.homs(x, y))) for x, y in pairs))
    return _record(
        "finite_limits",
        "For a schema whose category is finite, the contexts with several variables and the "
        "objects cut out by equations, with morphisms given by terms, have products, "
        "equalizers and pullbacks, and each model of the schema theory sends them to sets and "
        "functions compatibly with identities and composition (instance-checked on a listed "
        "family of objects; that "
        "these are all the morphisms of the syntactic category between such objects is not "
        "checked).",
        "An involution and a map of order three with their fixed points, the square of the "
        "plain object and the graph of the map, and a commuting square with its pullback "
        "object; every model on three points, or on two points for each sort of the square. "
        f"Category laws on {sum(c['triples'] for c in cases)} composable triples, products "
        f"in {sum(c['product_cases'] for c in cases)} cases, equalizers in "
        f"{sum(c['equalizer_cases'] for c in cases)} cases "
        f"({sum(c['equalizer_distinct'] for c in cases)} with two different morphisms), "
        f"pullbacks in {sum(c['pullback_cases'] for c in cases)} cases, and "
        f"{sum(c['semantic_cases'] for c in cases)} morphisms interpreted in models.",
        "numbers of morphisms " + "; ".join(expected),
        "numbers of morphisms " + "; ".join(observed),
        side=passed,
    )


def _check_coherent_formulas() -> EnumerationCheck:
    """Entailment between coherent formulas of a schema theory, images and functional relations."""
    from .logic import TOP, App, Eq, Exists, Var

    # Decided by hand for the involution t with t(t(x)) = x. Truth entails that x is a
    # value of t, since x = t(t(x)): yes. Truth does not entail t(x) = x, since a swap of
    # two points is a model: no. The image of the inclusion of the fixed points is the
    # formula t(y) = y, each way: yes. Over the empty context truth does not entail that
    # a point exists, since the structure with no points is a model: no.
    expected = "yes, no, yes, no"
    cases = cartesian.examples()
    presentation, family, _models = cases[0]
    cart = cartesian.Cartesian(presentation)
    x, y = Var("x", "X"), Var("y", "X")
    fixed, plain = family[1], family[0]
    (inclusion,) = cart.homs(fixed, plain)
    ys, image = coherent.image(cart, inclusion)
    decisions = [
        coherent.entails(cart, (x,), TOP, Exists(y, Eq(App("t", (y,)), x))),
        coherent.entails(cart, (x,), TOP, Eq(App("t", (x,)), x)),
        coherent.equivalent(cart, ys, image, Eq(App("t", (ys[0],)), ys[0])),
        coherent.entails(cart, (), TOP, Exists(x, TOP)),
    ]
    results = [coherent.check(p, f, m) for p, f, m in cases]
    return _record(
        "coherent_formulas",
        "For a schema whose category is finite, entailment between coherent formulas of the "
        "schema theory in all set-valued models is decided at the generic assignments of the "
        "models that the disjuncts of the premise present; the image of a term-defined "
        "morphism is a formula with the same denotation; and every functional relation among "
        "a bounded list of candidates is defined by a term (instance-checked; that truth in "
        "all models is provability is the completeness theorem, cited).",
        "The schemas and families of the finite-limit check, with every model on carriers of "
        "at most one element for each sort added, the empty model among them. "
        f"{sum(r['pairs'] for r in results)} pairs of formulas "
        f"({sum(r['entailed'] for r in results)} entailed, each holding in every listed model; "
        f"{sum(r['refuted'] for r in results)} refuted, each with a confirmed countermodel), "
        f"{sum(r['image_cases'] for r in results)} images compared in models, and "
        f"{sum(r['candidates'] for r in results)} candidate relations of which "
        f"{sum(r['functional'] for r in results)} are functional and "
        f"{sum(r['matched'] for r in results)} are matched to a term-defined morphism.",
        "decisions " + expected,
        "decisions " + ", ".join("yes" if d else "no" for d in decisions),
        side=all(bool(r["passed"]) for r in results),
    )


def _check_inversion() -> EnumerationCheck:
    """Bayesian inversion as a translation: preserved exactly when the evidence is invertible."""
    tensors = {"A": ((1, 0), (0, 1)), "D": (1, 0)}
    expected_parts, observed_parts = [], []
    agree = True
    for modulus in (3, 4):
        counts = inversion.field_check(modular(modulus), tensors)
        theories = GenerativeTheories(shape_of(tensors), exact(modular(modulus)))
        values = range(modulus)
        models = invertible = matching = 0
        # Every stochastic model, listed here from its entries: both columns of A and the
        # prior sum to one. The evidence of an outcome is invertible when it is coprime
        # to the modulus, and the posterior is then the joint mass times its inverse.
        for a00, a01, a10, a11, d0, d1 in product(values, repeat=6):
            if (a00 + a10) % modulus != 1 or (a01 + a11) % modulus != 1:
                continue
            if (d0 + d1) % modulus != 1:
                continue
            models += 1
            assignment = {"A": ((a00, a01), (a10, a11)), "D": (d0, d1)}
            for outcome, row in enumerate(((a00, a01), (a10, a11))):
                joint = [(row[0] * d0) % modulus, (row[1] * d1) % modulus]
                total = sum(joint) % modulus
                if math.gcd(total, modulus) != 1:
                    continue
                invertible += 1
                inverse = pow(total, -1, modulus)
                wanted = [[(j * inverse) % modulus] for j in joint]
                found = inversion.report(theories, assignment, outcome)
                matching += list(found["posterior"].values()) == wanted
        agree = agree and counts["invertible_failed"] == counts["not_invertible_preserved"] == 0
        expected_parts.append(
            f"Z/{modulus}: models {models}; invertible {invertible}; posteriors as computed "
            f"{invertible}"
        )
        observed_parts.append(
            f"Z/{modulus}: models {counts['models']}; invertible "
            f"{counts['invertible_preserved']}; posteriors as computed {matching}"
        )
    return _record(
        "inversion",
        "Bayesian inversion is a translation of the posterior theory into the stochastic "
        "theory that sends the posterior relation to Bayes' rule with the division cleared. "
        "Its translated sequents hold in a model exactly when the evidence is invertible, "
        "and the posterior is then the joint mass times the inverse of the evidence.",
        "Two outcomes and two states, tensors A and D, over the integers modulo 3 and 4; "
        "every stochastic model and each outcome.",
        "; ".join(expected_parts),
        "; ".join(observed_parts),
        side=agree,
    )


def _check_factorized_inversion() -> EnumerationCheck:
    """Inversion through a likelihood over two state factors, with the marginals."""
    shape = Shape(
        {"O": 2, "S_a": 2, "S_b": 2},
        (
            Parameter("A", ("O", "S_a", "S_b"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("D_b", ("S_b",), 0),
        ),
    )
    theories = GenerativeTheories(shape, exact(modular(2)))
    counts = inversion.joint_field_check(theories, "A")
    # Counted by hand over the integers modulo two. A stochastic model has four columns
    # of the likelihood and two priors, each with two entries summing to one: 2 ** 6 = 64
    # models, and two outcomes each. The two evidences of a model sum to one, so exactly
    # one of them is one and the other is zero: 64 invertible cases and 64 that are not.
    models, invertible = 64, 64
    return _record(
        "factorized_inversion",
        "For a likelihood over two state factors, the inversion translation sends the "
        "posterior on joint states to Bayes' rule with the division cleared, and the "
        "posterior marginal of each factor to the same rule for the summed joint masses. "
        "The translated sequents of the joint theory and of each marginal theory hold in a "
        "model exactly when the evidence is invertible, and each marginal value is then the "
        "sum of the joint values over the other factor.",
        "Two outcomes and two state factors with two states each, tensors A, D_a and D_b, "
        "over the integers modulo 2; every stochastic model and each outcome.",
        f"models {models}; cases {2 * models}; invertible and preserved {invertible}; not "
        f"invertible and failed {2 * models - invertible}; marginals agreeing {2 * models}",
        f"models {counts['models']}; cases {counts['cases']}; invertible and preserved "
        f"{counts['invertible_preserved']}; not invertible and failed "
        f"{counts['not_invertible_failed']}; marginals agreeing {counts['marginals_agree']}",
        side=counts["invertible_failed"] == counts["not_invertible_preserved"] == 0,
    )


def _check_factorized_inversion_slow() -> EnumerationCheck:
    """Inversion through a likelihood over two state factors, over the integers modulo 3.

    Slow tier: unlike modulo 2, counting invertible evidences by hand needs a loop, not
    a formula, and the symbolic evaluator's per-model cost makes the whole check take
    some seconds rather than a fraction of one. Run with ``categorical-gnn check --slow``.
    """
    modulus = 3
    values = range(modulus)
    columns = [(x, (1 - x) % modulus) for x in values]
    models = 0
    invertible = 0
    not_invertible = 0
    for c00, c01, c10, c11 in product(columns, repeat=4):
        for d_a in columns:
            for d_b in columns:
                models += 1
                for o in range(2):
                    row = (c00[o], c01[o], c10[o], c11[o])
                    evidence = (
                        row[0] * d_a[0] * d_b[0]
                        + row[1] * d_a[0] * d_b[1]
                        + row[2] * d_a[1] * d_b[0]
                        + row[3] * d_a[1] * d_b[1]
                    ) % modulus
                    if evidence != 0:
                        invertible += 1
                    else:
                        not_invertible += 1
    shape = Shape(
        {"O": 2, "S_a": 2, "S_b": 2},
        (
            Parameter("A", ("O", "S_a", "S_b"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("D_b", ("S_b",), 0),
        ),
    )
    theories = GenerativeTheories(shape, exact(modular(modulus)))
    counts = inversion.joint_field_check(theories, "A")
    return _record(
        "factorized_inversion_slow",
        "For a likelihood over two state factors, the inversion translation sends the "
        "posterior on joint states to Bayes' rule with the division cleared, and the "
        "posterior marginal of each factor to the same rule for the summed joint masses. "
        "The translated sequents of the joint theory and of each marginal theory hold in a "
        "model exactly when the evidence is invertible, and each marginal value is then the "
        "sum of the joint values over the other factor.",
        "Two outcomes and two state factors with two states each, tensors A, D_a and D_b, "
        "over the integers modulo 3; every stochastic model and each outcome.",
        f"models {models}; cases {2 * models}; invertible and preserved {invertible}; not "
        f"invertible and failed {not_invertible}; marginals agreeing {2 * models}",
        f"models {counts['models']}; cases {counts['cases']}; invertible and preserved "
        f"{counts['invertible_preserved']}; not invertible and failed "
        f"{counts['not_invertible_failed']}; marginals agreeing {counts['marginals_agree']}",
        side=counts["invertible_failed"] == counts["not_invertible_preserved"] == 0,
        tier="slow",
    )


def enumeration_checks() -> list[EnumerationCheck]:
    """Run every standard-tier exhaustive instance check, in a fixed order.

    The whole set runs in a few seconds. Each record states its scope, so a pass says
    that a construction agrees with an independent count on those finite cases and
    nothing more. :func:`slow_enumeration_checks` holds the opt-in slow tier.
    """
    theories = GenerativeTheories(shape_of(COIN), exact(grid(2)))
    assignments = list(theories.enumerate_architecture())
    models = [theories.model(t) for t in assignments]
    return [
        _check_schema_models(),
        _check_hard_coding(),
        _check_coequalizer(),
        _check_coequalizer_morphisms(),
        _check_pushout(),
        _check_pushout_morphisms(),
        _check_pushout_transport(),
        _check_architecture_z2(),
        _check_fixed_unique(theories, assignments, models),
        _check_eval_fiber(theories, assignments, models),
        _check_factorized_z2(),
        _check_term_category(),
        _check_finite_limits(),
        _check_coherent_formulas(),
        _check_inversion(),
        _check_factorized_inversion(),
    ]


def slow_enumeration_checks() -> list[EnumerationCheck]:
    """Run every opt-in, slow-tier exhaustive instance check, in a fixed order.

    Takes some seconds, not a few. Not part of :func:`enumeration_checks`, so
    :func:`build_ledger` and the gate never run it unless asked to.
    """
    return [_check_factorized_inversion_slow()]


def inversion_source_sha256() -> str:
    """The digest of ``inversion.py``'s source, which the persisted slow tier is checked against."""
    return sha256(Path(__file__).with_name("inversion.py").read_bytes()).hexdigest()


def write_slow_checks(path: Path = SLOW_CHECKS_PATH) -> list[EnumerationCheck]:
    """Run the opt-in slow tier and persist it, with a digest of ``inversion.py``.

    ``categorical-gnn check --slow`` calls this, and it is the one command that makes
    the modulo-3 factorized inversion result reproducible. A build reads the persisted
    file with :func:`read_slow_checks` instead of rerunning the tier, and fails if it is
    missing or stale against the current source.
    """
    checks = slow_enumeration_checks()
    record = {
        "source_sha256": inversion_source_sha256(),
        "checks": [c.to_dict() for c in checks],
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return checks


def read_slow_checks(path: Path = SLOW_CHECKS_PATH) -> dict[str, Any] | None:
    """Read the slow tier :func:`write_slow_checks` persisted, or ``None`` if there is none."""
    if not path.exists():
        return None
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


# ---------------------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------------------


def _jsonable(value: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize tuples and nested dataclass output to plain JSON types."""
    normalized: dict[str, Any] = json.loads(json.dumps(value))
    return normalized


def pin_of(distribution: str) -> dict[str, str | None]:
    """The installed version and git commit of a distribution, ``None`` where unknown.

    The commit comes from the ``vcs_info`` of the distribution's ``direct_url.json``, which
    is present for an installation from a git revision and absent for one from an index.
    """
    if distribution == "generalized-notation-notation":
        from gnn.model_record import gnn_identity

        reader = gnn_identity()
        return {
            "distribution": distribution,
            "version": reader["version"],
            "commit": reader["commit"],
        }
    entry: dict[str, str | None] = {"distribution": distribution, "version": None, "commit": None}
    try:
        dist = metadata.distribution(distribution)
    except metadata.PackageNotFoundError:
        return entry
    entry["version"] = dist.version
    raw = dist.read_text("direct_url.json")
    if raw:
        entry["commit"] = json.loads(raw).get("vcs_info", {}).get("commit_id")
    return entry


def read_pins() -> dict[str, Any]:
    """Installed versions and git commits of the pinned dependencies and the interpreter."""
    pins: dict[str, Any] = {key: pin_of(name) for key, name in PINNED_DISTRIBUTIONS}
    info = sys.version_info
    pins["python"] = {"version": f"{info.major}.{info.minor}.{info.micro}"}
    return pins


def _totals(models: list[ModelAnalysis], checks: list[EnumerationCheck]) -> dict[str, Any]:
    per_arithmetic: dict[str, dict[str, int]] = {}
    for key, _ in ARITHMETICS:
        rows = [m.result(key) for m in models]
        outer = [
            next(r for r in m.action_outer if r.key == key)
            for m in models
            if m.action_outer is not None
        ]
        per_arithmetic[key] = {
            "architecture_models": sum(r.architecture_model for r in rows),
            "stochastic_models": sum(r.stochastic_model for r in rows),
            "stochastic_failures": sum(not r.stochastic_model for r in rows),
            "fixing_holds": sum(r.fixing_holds for r in rows),
            "fixed_models": sum(r.fixed_model for r in rows),
            "evaluated": sum(r.evaluation is not None for r in rows),
            "law_models": sum(r.evaluation is not None and r.evaluation.law_is_model for r in rows),
            "action_outer_readings": len(outer),
            "action_outer_stochastic_models": sum(r.stochastic_model for r in outer),
        }
    return {
        "models": len(models),
        "enumeration_checks": len(checks),
        "enumeration_passed": sum(c.passed for c in checks),
        "per_arithmetic": per_arithmetic,
    }


def build_ledger(models_dir: Path | None = None) -> dict[str, Any]:
    """Compute every result and return it as a JSON-serializable dictionary.

    ``models_dir`` defaults to the repository's ``models`` directory. Models appear in
    file-name order. The dictionary has the keys ``schema_version``, ``models``,
    ``factorized``, ``enumeration``, ``pins`` and ``totals``.

    ``models`` holds the files of the directory itself, which are in the single-factor
    layout. ``factorized`` holds one record of
    :func:`categorical_gnn.factorized.record` for each file of its ``factorized``
    subdirectory, in file-name order, and is empty when there is no such subdirectory.
    The enumeration checks and the per-arithmetic totals are about ``models`` only.
    ``indexed`` records exact column defects, source hashes and schedule semantics.
    ``routed_composition`` is an optional per-instance receipt when the source checkout
    supplies the matching corpus and its authored chain manifest.
    ``slow`` holds the opt-in slow tier :func:`read_slow_checks` last persisted, or
    ``None`` if `categorical-gnn check --slow` has never been run.
    """
    from . import composition, factorized, indexed

    root = REPOSITORY_ROOT if models_dir is None else models_dir.resolve().parent
    paths = model_paths(models_dir)
    if not paths:
        where = gnn_io.MODELS if models_dir is None else models_dir
        raise gnn_io.GnnError(f"no GNN model files in {where}")
    models = [analyze_model(gnn_io.load(p), root=root) for p in paths]
    checks = enumeration_checks()
    factored = [
        factorized.record(path)
        for path in model_paths(
            (gnn_io.MODELS if models_dir is None else models_dir) / "factorized"
        )
    ]
    totals = _totals(models, checks)
    totals["factorized_models"] = len(factored)
    totals["factorized_stochastic_models"] = sum(
        bool(r["verdicts"]["rationals"]["stochastic_model"]) for r in factored
    )
    # Composition is evidence about a particular interpretation of the shipped corpus.
    # Other corpora and installed wheels need no copy of the manuscript example.
    chain_file = REPOSITORY_ROOT / "docs" / "examples" / "likelihood-chain.json"
    corpus = models_dir if models_dir is not None else gnn_io.default_models_dir()
    chain = {}
    if corpus.resolve() == gnn_io.MODELS.resolve() and chain_file.is_file():
        chain = {"routed_composition": composition.check_manifest(chain_file)}
    return {
        **chain,
        "schema_version": LEDGER_SCHEMA_VERSION,
        "models": [m.to_dict() for m in models],
        "factorized": json.loads(json.dumps(factored)),
        "indexed": indexed.indexed_records(corpus / "indexed"),
        "enumeration": [c.to_dict() for c in checks],
        "slow": read_slow_checks(),
        "pins": read_pins(),
        "totals": totals,
    }


# ---------------------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------------------


def _result_lines(result: ArithmeticResult, indent: str) -> list[str]:
    lines = [
        f"{indent}{result.name} ({result.logic} logic): sequents "
        f"{result.architecture_sequents} architecture, {result.stochastic_sequents} stochastic, "
        f"{result.fixed_sequents} fixed",
        f"{indent}  architecture model: {_yes_no(result.architecture_model)}; stochastic model: "
        f"{_yes_no(result.stochastic_model)}; fixing sequents hold: "
        f"{_yes_no(result.fixing_holds)}",
    ]
    if result.failing:
        lines.append(f"{indent}  failing: {'; '.join(f.text for f in result.failing)}")
    if result.evaluation is not None:
        evaluation = result.evaluation
        unpreserved = "; ".join(evaluation.unpreserved) or "none"
        lines.append(
            f"{indent}  predicted outcome law: ({', '.join(evaluation.law)}); "
            f"unpreserved source sequents: {unpreserved}"
        )
    return lines


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def format_analysis(analysis: ModelAnalysis) -> str:
    """A human-readable report for one model."""
    shape = analysis.shape
    sizes = ", ".join(f"{k}={v}" for k, v in shape.sizes.items())
    lines = [
        f"{analysis.name}  ({analysis.path}, sha256 {analysis.sha256[:12]})",
        f"  section {analysis.section}; {analysis.variables} variables; {analysis.directed} "
        f"directed and {analysis.undirected} undirected connections",
        f"  schema: {analysis.schema_objects} objects, {analysis.schema_arrows} arrows; theory "
        f"{analysis.schema_sorts} sorts, {analysis.schema_operations} operations, "
        f"{analysis.schema_sequents} sequents; fragment {analysis.schema_fragment}",
        f"  shape: {sizes}; tensors {', '.join(shape.tensors)}; {shape.entry_count} entries",
    ]
    for result in analysis.results:
        lines.extend(_result_lines(result, "  "))
    if analysis.action_outer is not None:
        lines.append("  three-axis B read as [action][next][previous]:")
        for result in analysis.action_outer:
            lines.extend(_result_lines(result, "    "))
    elif analysis.action_outer_error:
        lines.append(f"  action-outer reading not possible: {analysis.action_outer_error}")
    return "\n".join(lines)


def format_check(check: EnumerationCheck) -> str:
    """One line for a passing enumeration check, three for a failing one."""
    if check.passed:
        return f"PASS {check.id}: {check.observed}"
    return f"FAIL {check.id}\n  expected: {check.expected}\n  observed: {check.observed}"


def check_exit_code(checks: list[EnumerationCheck], fixing_failures: int) -> int:
    """Zero when every enumeration check passed and every fixing check held, else one.

    A model that fails the stochastic theory is a result and does not enter this count.
    """
    return 0 if fixing_failures == 0 and all(c.passed for c in checks) else 1
