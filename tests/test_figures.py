"""Figures are built from real repository models, checked for size and determinism."""

import re
from functools import reduce
from pathlib import Path

import pytest
from discopy import markov
from matplotlib.text import Text
from PIL import Image

from categorical_gnn import figures, gnn_io
from categorical_gnn.arithmetic import modular
from categorical_gnn.category import Arrow, Presentation
from categorical_gnn.diagrams import (
    exact_tensors,
    generative_diagram,
    predictive_diagram,
    theory_summary,
)
from categorical_gnn.figures import (
    FIG_WIDTH,
    LABEL_FRACTIONS,
    PALETTE,
    FigureError,
    build_schema_figure,
    draw_law_checks,
    draw_schema,
    draw_string_diagram,
    draw_theory_tower,
    schema_layout,
)
from categorical_gnn.generative import GenerativeTheories, exact, shape_of

MODELS = ("markov_chain", "simple_mdp", "static_perception", "hmm_baseline")
DENSE = ("hmm_baseline", "actinf_pomdp_agent")
WIDTH_PX = round(FIG_WIDTH * 200)


def assert_figure(png: Path) -> tuple[int, int]:
    """The PNG and its SVG exist and are non-empty; return the pixel size."""
    svg = png.with_suffix(".svg")
    assert png.is_file() and png.stat().st_size > 0
    assert svg.is_file() and svg.stat().st_size > 0
    assert svg.read_text(encoding="utf-8").lstrip().startswith(("<?xml", "<svg"))
    with Image.open(png) as image:
        width, height = image.size
    assert height <= 0.75 * width + 1
    return width, height


def assert_deterministic(draw, tmp_path: Path, *args) -> None:
    first = draw(*args, tmp_path / "one" / "fig")
    second = draw(*args, tmp_path / "two" / "fig")
    assert first.read_bytes() == second.read_bytes()
    assert first.with_suffix(".svg").read_bytes() == second.with_suffix(".svg").read_bytes()
    svg = first.with_suffix(".svg").read_text(encoding="utf-8")
    assert "<dc:date>" not in svg and "Matplotlib v" not in svg
    assert b"Software" not in first.read_bytes()


@pytest.fixture
def diamond() -> Presentation:
    return Presentation(
        "Diamond",
        ("a", "b", "c", "d"),
        (
            Arrow("f", "a", "b"),
            Arrow("g", "a", "c"),
            Arrow("h", "b", "d"),
            Arrow("k", "c", "d"),
            Arrow("long", "a", "d"),
        ),
    )


def test_the_palette_is_five_distinct_hex_colors():
    assert len(PALETTE) == 5 == len(set(PALETTE))
    assert all(re.fullmatch(r"#[0-9a-f]{6}", color) for color in PALETTE)


def test_layout_is_layered_left_to_right_and_deterministic(diamond):
    layout = schema_layout(diamond)
    assert layout == schema_layout(diamond)
    assert layout["a"][0] == 0 and layout["d"][0] == 4
    assert layout["b"][0] == layout["c"][0] == 2
    assert layout["b"][1] != layout["c"][1]
    assert len(set(layout.values())) == 4


def test_layout_of_cyclic_schemas_sits_on_a_circle(involution_schema, graph_schema):
    assert schema_layout(involution_schema) == {
        "X": (0.0, 0.0)
    }  # a loop alone is no cycle of layers
    two_cycle = Presentation("Two", ("x", "y"), (Arrow("p", "x", "y"), Arrow("q", "y", "x")))
    layout = schema_layout(two_cycle)
    assert layout["x"] == (1.6, 0.0) and layout["y"][0] == pytest.approx(-1.6)
    assert set(schema_layout(graph_schema)) == {"E", "V"}


def test_layout_gives_every_node_its_own_slot_in_the_repository_models():
    for name in MODELS:
        schema = gnn_io.connection_schema(gnn_io.load(name))
        layout = schema_layout(schema)
        assert set(layout) == set(schema.objects)
        assert len(set(layout.values())) == len(layout)
        for column in {x for x, _ in layout.values()}:
            rows = sorted(y for x, y in layout.values() if x == column)
            assert all(b - a >= 1 - 1e-9 for a, b in zip(rows, rows[1:], strict=False))


@pytest.mark.parametrize("name", MODELS)
def test_schema_figures_are_built_and_deterministic(name, tmp_path):
    schema = gnn_io.connection_schema(gnn_io.load(name))
    png = draw_schema(schema, tmp_path / name)
    width, _ = assert_figure(png)
    assert width == WIDTH_PX
    assert_deterministic(draw_schema, tmp_path, schema)


def test_schema_figure_handles_loops_parallel_arrows_and_labels(tmp_path):
    loop = Presentation(
        "Loops",
        ("X", "Y", "x-y"),
        (
            Arrow("t", "X", "X"),
            Arrow("p", "X", "Y"),
            Arrow("q", "X", "Y"),
            Arrow("back", "Y", "X"),
            Arrow("x-y.left", "x-y", "X"),
        ),
    )
    png = draw_schema(loop, tmp_path / "loops", label_arrows=True, label_apex=True)
    assert_figure(png)
    plain = draw_schema(loop, tmp_path / "plain")
    assert png.read_bytes() != plain.read_bytes()
    both = Presentation(
        "Skip", ("a", "b", "c"), (Arrow("f", "a", "b"), Arrow("g", "b", "c"), Arrow("h", "a", "c"))
    )
    assert_figure(draw_schema(both, tmp_path / "skip", label_arrows=True))


def test_suffixes_are_normalized_to_png_and_svg(tmp_path, diamond):
    png = draw_schema(diamond, tmp_path / "named.svg")
    assert png == tmp_path / "named.png" and (tmp_path / "named.svg").is_file()


def tower_rows():
    """Real counts: the Z/2 coin-prior shape, enumerated exactly."""
    tensors = {"A": ((1,), (0,)), "D": (1,)}
    theories = GenerativeTheories(shape_of(tensors), exact(modular(2)))
    assignments = list(theories.enumerate_architecture())
    models = [theories.model(t) for t in assignments]
    chain = [
        ("Arch", theories.architecture, "architecture"),
        ("Stoch", theories.stochastic, "+ law sequents"),
        ("Fixed", theories.fixed(tensors), "+ weight fixing"),
    ]
    rows = []
    for name, theory, via in chain:
        rows.append(
            {
                "name": name,
                "sequents": theory_summary(theory)["sequents"],
                "models": sum(1 for m in models if m.is_model(theory)),
                "via": via,
            }
        )
    return rows


def test_theory_tower_is_built_from_enumerated_models(tmp_path):
    rows = tower_rows()
    assert [r["models"] for r in rows] == [8, 2, 1]
    assert rows[1]["sequents"] > rows[0]["sequents"]
    png = draw_theory_tower(rows, tmp_path / "tower")
    width, _ = assert_figure(png)
    assert width == WIDTH_PX
    assert_deterministic(draw_theory_tower, tmp_path, rows)
    bare = [{"name": "Only", "sequents": 0}]
    assert_figure(draw_theory_tower(bare, tmp_path / "bare"))
    single = [{"name": "A", "sequents": 3, "models": 1}, {"name": "B", "sequents": 5}]
    assert_figure(draw_theory_tower(single, tmp_path / "single"))


def test_theory_tower_refuses_malformed_rows(tmp_path):
    with pytest.raises(FigureError):
        draw_theory_tower([], tmp_path / "x")
    with pytest.raises(FigureError):
        draw_theory_tower([{"name": "A"}], tmp_path / "x")


def collapse(rows):
    """Sum a nested tensor over its first axis."""

    def add(left, right):
        if isinstance(left, tuple):
            return tuple(add(x, y) for x, y in zip(left, right, strict=True))
        return left + right

    return reduce(add, rows)


def flatten(value):
    if isinstance(value, tuple):
        for item in value:
            yield from flatten(item)
    else:
        yield value


def law_table():
    """Real records: does each model's A, B and D have unit sums along its first axis?"""
    records = []
    for name in MODELS:
        tensors = exact_tensors(gnn_io.load(name).tensors)
        for label in ("A", "B", "D"):
            ok = all(total == 1 for total in flatten(collapse(tensors[label])))
            records.append({"model": name, "column": f"unit {label}", "passed": ok})
    return records


def test_law_check_matrix_marks_pass_and_fail(tmp_path):
    records = law_table()
    assert len(records) == 12 and all(r["passed"] for r in records)
    failing = [*records[:-1], {**records[-1], "passed": False}]
    mixed = draw_law_checks(failing, tmp_path / "mixed")
    assert mixed.read_bytes() != draw_law_checks(records, tmp_path / "all").read_bytes()
    png = draw_law_checks(records, tmp_path / "checks")
    width, _ = assert_figure(png)
    assert width == WIDTH_PX
    assert_deterministic(draw_law_checks, tmp_path, records)


def test_law_check_matrix_handles_gaps_tilt_and_bad_input(tmp_path):
    ragged = [
        {"model": "m1", "column": "short", "passed": True},
        {"model": "m2", "column": "a rather long column name", "passed": False},
        {"model": "m2", "column": "short", "passed": True},
    ]
    gapped = draw_law_checks(ragged, tmp_path / "gap")
    assert_figure(gapped)
    flat = draw_law_checks([{"model": "m", "column": "c", "passed": True}], tmp_path / "flat")
    assert_figure(flat)
    with pytest.raises(FigureError):
        draw_law_checks([], tmp_path / "x")
    with pytest.raises(FigureError):
        draw_law_checks([{"model": "m"}], tmp_path / "x")


@pytest.mark.parametrize("name", MODELS)
def test_string_diagrams_are_built_for_each_model(name, tmp_path):
    shape = shape_of(gnn_io.load(name).tensors)
    for build in (generative_diagram, predictive_diagram):
        diagram = build(shape)
        png = draw_string_diagram(diagram, tmp_path / f"{name}-{build.__name__}")
        assert_figure(png)
    assert_deterministic(draw_string_diagram, tmp_path, generative_diagram(shape))


def test_string_diagram_covers_every_generator(tmp_path):
    s, o = markov.Ty("S"), markov.Ty("O")
    diagram = (
        markov.Box("D", markov.Ty(), s)
        >> markov.Copy(s, 3)
        >> (markov.Box("A", s, o) @ markov.Swap(s, s))
        >> (markov.Id(o) @ markov.Discard(s) @ markov.Id(s))
    )
    assert_figure(draw_string_diagram(diagram, tmp_path / "all"))
    two_in = markov.Box("B", s @ o, s) >> markov.Discard(s)
    assert_figure(draw_string_diagram(two_in, tmp_path / "joined"))
    assert_figure(draw_string_diagram(markov.Id(s @ o), tmp_path / "identity"))
    wide = markov.Copy(s, 4) >> markov.Box("G", s @ s @ s, s) @ markov.Id(s)
    assert_figure(draw_string_diagram(wide, tmp_path / "wide"))


def test_module_never_touches_pyplot():
    assert not hasattr(figures, "plt")
    source = Path(figures.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+matplotlib(\.pyplot| import pyplot)", source, re.M)
    assert ".show(" not in source


# ----------------------------------------------------------------------------------------
# Arrow labels on dense schemas


def label_boxes(figure):
    """Window extents of the arrow-label texts, in drawing order, by the Agg renderer."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    return [
        (t.get_text(), Text.get_window_extent(t, renderer))
        for t in figure.findobj(Text)
        if t.get_gid() == "arrow-label"
    ]


def node_boxes(figure):
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    return [
        (t.get_text(), Text.get_window_extent(t, renderer))
        for t in figure.axes[0].texts
        if t.get_gid() != "arrow-label"
    ]


def meet(a, b):
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


@pytest.mark.parametrize("name", [*DENSE, *MODELS])
def test_arrow_labels_never_collide_with_each_other_or_with_nodes(name):
    schema = gnn_io.connection_schema(gnn_io.load(name))
    figure = build_schema_figure(schema, label_arrows=True)
    labels = label_boxes(figure)
    drawn = [a for a in schema.arrows if "." not in a.name]
    assert len(labels) == len(drawn) > 0
    assert {text for text, _ in labels} == {a.name for a in drawn}
    for i, (ta, a) in enumerate(labels):
        for tb, b in labels[i + 1 :]:
            assert not meet(a, b), f"{ta} overlaps {tb}"
        for node, box in node_boxes(figure):
            assert not meet(a, box), f"label {ta} overlaps the node {node}"
    width, height = figure.bbox.width, figure.bbox.height
    assert all(b.x0 >= 0 and b.y0 >= 0 and b.x1 <= width and b.y1 <= height for _, b in labels)


def test_label_fractions_start_in_the_middle_and_are_distinct():
    assert LABEL_FRACTIONS[0] == 0.5
    assert len(set(LABEL_FRACTIONS)) == len(LABEL_FRACTIONS)
    assert all(0.1 < f < 0.9 for f in LABEL_FRACTIONS)


def test_curve_point_follows_the_arc3_construction():
    from categorical_gnn.figures import _boxes_meet, _curve_point

    # A straight chord: the midpoint is the average and the normal is a quarter turn.
    x, y, nx, ny = _curve_point((0.0, 0.0), (4.0, 0.0), 0.0, 0.5)
    assert (x, y) == (2.0, 0.0) and (nx, ny) == (-0.0, 1.0)
    # rad = 0.5 puts the control point at (2, -2); the curve at t = 0.5 is the average of
    # the start, twice the control point and the end: (0 + 2*2 + 4, 0 + 2*-2 + 0) / 4.
    x, y, _, _ = _curve_point((0.0, 0.0), (4.0, 0.0), 0.5, 0.5)
    assert (x, y) == (2.0, -1.0)
    assert _boxes_meet((0, 0, 2, 2), (1, 1, 3, 3))
    assert not _boxes_meet((0, 0, 2, 2), (2, 0, 3, 2))  # touching edges do not overlap


def test_labels_stay_off_unless_requested():
    schema = gnn_io.connection_schema(gnn_io.load("actinf_pomdp_agent"))
    assert label_boxes(build_schema_figure(schema)) == []
    assert label_boxes(build_schema_figure(schema, label_arrows=True))


def test_labels_sit_on_loops_and_avoid_each_other():
    crowded = Presentation(
        "Crowded",
        ("X", "Y"),
        (
            Arrow("t", "X", "X"),
            Arrow("u", "X", "X"),
            Arrow("p", "X", "Y"),
            Arrow("q", "X", "Y"),
            Arrow("r", "X", "Y"),
        ),
    )
    figure = build_schema_figure(crowded, label_arrows=True)
    labels = label_boxes(figure)
    assert len(labels) == 5
    for i, (_, a) in enumerate(labels):
        assert all(not meet(a, b) for _, b in labels[i + 1 :])
