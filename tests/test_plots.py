"""Result plots are built from real repository models and measured for layout defects."""

import math
import re
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from discopy import markov
from matplotlib import rc_context
from matplotlib.text import Text
from PIL import Image

from categorical_gnn import gnn_io, plots
from categorical_gnn.arithmetic import decimal_rationals, grid
from categorical_gnn.category import Arrow, Presentation
from categorical_gnn.diagrams import generative_diagram, predictive_diagram, theory_summary
from categorical_gnn.fep_formal_bridge import load_crosswalk
from categorical_gnn.figures import FIG_WIDTH, FigureError
from categorical_gnn.generative import GenerativeTheories, exact, shape_of
from categorical_gnn.plots import (
    build_column_sums,
    build_crosswalk,
    build_fibers,
    build_schema_gallery,
    build_sequent_families,
    build_string_diagram_gallery,
    build_theory_diagram,
    build_tying,
    draw_column_sums,
    draw_crosswalk,
    draw_fibers,
    draw_schema_gallery,
    draw_sequent_families,
    draw_string_diagram_gallery,
    draw_theory_diagram,
    draw_tying,
)

MODELS = ("markov_chain", "simple_mdp", "static_perception", "hmm_baseline", "actinf_pomdp_agent")
WIDTH_PX = round(FIG_WIDTH * 200)


# ----------------------------------------------------------------------------------------
# Real data, computed here and independently of the plotting code


def schemas(names=MODELS):
    return [(name, gnn_io.connection_schema(gnn_io.load(name))) for name in names]


def column_records():
    """Real deviations of every distribution tensor's column sums from one.

    A column fixes every index but the first. The float sum is a left fold in float64 and
    the rational sum is exact on the decimal value that was written in the model file.
    """
    records = []
    for name in MODELS:
        tensors = gnn_io.load(name).tensors
        for label in ("A", "B", "D", "E"):
            if label not in tensors:
                continue
            tensor = tensors[label]
            if label == "B" and isinstance(tensor[0][0], tuple):
                # Some files write one matrix per action, which puts the action axis first.
                moved = gnn_io.action_outer(gnn_io.load(name)).tensors["B"]
                if _bad_columns(tensor) and not _bad_columns(moved):
                    tensor = moved
            if not isinstance(tensor[0], tuple):
                columns = {(): list(tensor)}
            else:
                columns = {}
                for index in product(*(range(n) for n in _shape(tensor)[1:])):
                    columns[index] = [_at(tensor, (i, *index)) for i in range(len(tensor))]
            for index, values in columns.items():
                total = 0.0
                for value in values:
                    total += value
                records.append(
                    {
                        "model": name,
                        "tensor": label,
                        "column": f"{label}[:, {', '.join(map(str, index))}]",
                        "float_deviation": abs(total - 1.0),
                        "rational_deviation": abs(
                            sum((Fraction(repr(float(v))) for v in values), Fraction(0)) - 1
                        ),
                        "tolerance": 1e-9,
                    }
                )
    return records


def _bad_columns(tensor):
    """Whether any column of a three-axis tensor is far from summing to one."""
    n0, n1, n2 = _shape(tensor)
    return any(
        abs(sum(tensor[i][j][k] for i in range(n0)) - 1) > 0.5 for j in range(n1) for k in range(n2)
    )


def _shape(tensor):
    out = []
    while isinstance(tensor, tuple):
        out.append(len(tensor))
        tensor = tensor[0]
    return tuple(out)


def _at(tensor, index):
    for i in index:
        tensor = tensor[i]
    return tensor


def fiber_data():
    """Enumerate every A, D assignment over the grid with two outcomes and two states.

    The candidates are the assignments whose columns each sum to one on the grid, which is
    decided here from the carrier points. The stochastic theory is then asked about every
    candidate. The law of a model is the prediction ``p(o) = sum_s A(o, s) D(s)``.
    """
    tensors = {"A": ((1, 0), (0, 1)), "D": (0, 1)}
    theories = GenerativeTheories(shape_of(tensors), exact(grid(2)))
    points = [Fraction(k, 2) for k in range(3)]
    columns = [(p, 1 - p) for p in points]
    laws: Counter[tuple[Fraction, ...]] = Counter()
    models = 0
    for c0, c1, d in product(columns, columns, columns):
        assignment = {"A": ((c0[0], c1[0]), (c0[1], c1[1])), "D": d}
        assert theories.model(assignment).is_model(theories.stochastic)
        law = tuple(sum(assignment["A"][o][s] * d[s] for s in range(2)) for o in range(2))
        laws[law] += 1
        models += 1
    records = [
        {"law": "(" + ", ".join(str(x) for x in law) + ")", "count": count}
        for law, count in laws.items()
    ]
    return records, models


def family_records():
    """Real sequent counts by family for the three theories of each repository model."""
    records = []
    for name in MODELS[:4]:
        model = gnn_io.load(name)
        theories = GenerativeTheories(shape_of(model.tensors), decimal_rationals())
        for label, theory in (
            ("Law", theories.outcome_laws),
            ("Stoch", theories.stochastic),
            ("Fixed", theories.fixed(model.tensors)),
        ):
            for family, count in theory_summary(theory)["sequent_families"].items():
                records.append({"model": name, "theory": label, "family": family, "count": count})
    return records


def crosswalk_records():
    entries = load_crosswalk().entries
    counts = Counter((e.relation, e.kind) for e in entries)
    return [{"relation": r, "kind": k, "count": c} for (r, k), c in counts.items()]


def tying_records(name="actinf_pomdp_agent"):
    """Parameter counts under structural hypotheses, computed from the shape."""
    shape = shape_of(gnn_io.load(name).tensors)
    entries = shape.entry_count
    constrained = 0
    for parameter in shape.parameters:
        cells = 1
        for sort in parameter.axes:
            cells *= shape.sizes[sort]
        if parameter.law_axis is not None:
            cells -= cells // shape.sizes[parameter.axes[parameter.law_axis]]
        constrained += cells
    return [
        {"hypothesis": "architecture", "dimension": entries},
        {"hypothesis": "columns sum to one", "dimension": constrained},
        {"hypothesis": "weights fixed", "dimension": 0, "models": 1},
    ]


def theory_square():
    """The square of theories above and their model classes below, with real counts."""
    records, models = fiber_data()
    nodes = [
        {
            "id": "law",
            "label": r"$\mathbb{T}_{\mathrm{law}}$",
            "row": 0,
            "col": 0,
            "caption": f"{len(records)} laws",
        },
        {
            "id": "stoch",
            "label": r"$\mathbb{T}_{\mathrm{stoch}}$",
            "row": 0,
            "col": 1,
            "caption": f"{models} models",
        },
        {"id": "fixed", "label": r"$\mathbb{T}_{\mathrm{fixed}}$", "row": 0, "col": 2},
        {"id": "Mlaw", "label": r"$\mathrm{Mod}(\mathbb{T}_{\mathrm{law}})$", "row": 1, "col": 0},
        {
            "id": "Mstoch",
            "label": r"$\mathrm{Mod}(\mathbb{T}_{\mathrm{stoch}})$",
            "row": 1,
            "col": 1,
            "caption": f"{models} models",
        },
        {
            "id": "Mfixed",
            "label": r"$\mathrm{Mod}(\mathbb{T}_{\mathrm{fixed}})$",
            "row": 1,
            "col": 2,
        },
    ]
    arrows = [
        {"source": "law", "target": "stoch", "label": "evaluation", "style": "interpretation"},
        {"source": "stoch", "target": "fixed", "label": "extends", "style": "inclusion"},
        {"source": "Mstoch", "target": "Mlaw", "label": "prediction", "style": "reduct"},
        {"source": "Mfixed", "target": "Mstoch", "label": "forget weights", "style": "reduct"},
        {"source": "stoch", "target": "Mstoch", "label": "Mod", "style": "interpretation"},
    ]
    return nodes, arrows


def diagrams():
    out = []
    for name in ("markov_chain", "simple_mdp", "actinf_pomdp_agent"):
        shape = shape_of(gnn_io.load(name).tensors)
        out.append((name, generative_diagram(shape)))
    out.append(
        ("simple_mdp predicted", predictive_diagram(shape_of(gnn_io.load("simple_mdp").tensors)))
    )
    return out


# ----------------------------------------------------------------------------------------
# Measurements


def assert_figure(png: Path, *, width: int | None = WIDTH_PX) -> tuple[int, int]:
    svg = png.with_suffix(".svg")
    assert png.is_file() and png.stat().st_size > 0
    assert svg.is_file() and svg.read_text(encoding="utf-8").lstrip().startswith(("<?xml", "<svg"))
    with Image.open(png) as image:
        w, h = image.size
    if width is not None:
        assert w == width
    assert h <= 0.8 * w
    return w, h


def assert_deterministic(draw, tmp_path: Path, *args) -> None:
    first = draw(*args, tmp_path / "one" / "fig")
    second = draw(*args, tmp_path / "two" / "fig")
    assert first.read_bytes() == second.read_bytes()
    assert first.with_suffix(".svg").read_bytes() == second.with_suffix(".svg").read_bytes()
    assert b"Software" not in first.read_bytes()


def text_boxes(figure):
    """Window extents of every drawn, non-empty text, ignoring annotation arrows.

    Tick labels are taken from the axes after drawing, so ticks outside the view limits,
    which are never drawn, are not measured.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    stale = {
        id(label)
        for axes in figure.axes
        for axis in (axes.xaxis, axes.yaxis)
        for tick in (*axis.majorTicks, *axis.minorTicks)
        for label in (tick.label1, tick.label2)
    }
    drawn = [t for t in figure.findobj(Text) if id(t) not in stale]
    for axes in figure.axes:
        if not axes.axison:
            continue
        for axis in (axes.xaxis, axes.yaxis):
            low, high = sorted(axis.get_view_interval())
            drawn.extend(
                tick.label1
                for tick in axis.get_major_ticks()
                if low - 1e-9 <= tick.get_loc() <= high + 1e-9
            )
    return [
        (t.get_text(), Text.get_window_extent(t, renderer))
        for t in drawn
        if t.get_visible() and t.get_text().strip()
    ]


def assert_clean_text(figure, *, minimum_pt: float = 7.0) -> None:
    """No two texts overlap, none leaves the page, and none is below ``minimum_pt``."""
    boxes = text_boxes(figure)
    assert boxes
    width, height = figure.bbox.width, figure.bbox.height
    for text, box in boxes:
        assert box.x0 >= -1 and box.y0 >= -1, text
        assert box.x1 <= width + 1 and box.y1 <= height + 1, text
    for i, (ta, a) in enumerate(boxes):
        for tb, b in boxes[i + 1 :]:
            overlap = (
                a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5
            )
            assert not overlap, f"{ta!r} overlaps {tb!r}"
    for artist in figure.findobj(Text):
        if artist.get_visible() and artist.get_text().strip():
            assert artist.get_fontsize() >= minimum_pt - 1e-9, artist.get_text()


# ----------------------------------------------------------------------------------------
# 1. Schema gallery


@pytest.mark.parametrize("count", [1, 2, 4, 5, 9, 13])
def test_schema_gallery_adapts_its_grid_to_the_panel_count(count, tmp_path):
    panels = (schemas() * 3)[:count]
    figure = build_schema_gallery(panels)
    names = {t for t, _ in text_boxes(figure)}
    assert {name for name, _ in panels} <= names
    png = draw_schema_gallery(panels, tmp_path / "g")
    assert_figure(png)


def test_schema_gallery_of_the_repository_models_is_clean_and_deterministic(tmp_path):
    panels = schemas()
    assert_clean_text(build_schema_gallery(panels))
    png = draw_schema_gallery(panels, tmp_path / "gallery")
    width, height = assert_figure(png)
    assert height > 0.25 * width
    assert_deterministic(draw_schema_gallery, tmp_path, panels)


def test_schema_gallery_handles_loops_cycles_and_a_single_object(tmp_path):
    odd = [
        ("one", Presentation("One", ("X",))),
        ("loop", Presentation("Loop", ("X",), (Arrow("t", "X", "X"),))),
        ("cycle", Presentation("C", ("x", "y"), (Arrow("p", "x", "y"), Arrow("q", "y", "x")))),
    ]
    assert_figure(draw_schema_gallery(odd, tmp_path / "odd"))
    assert_clean_text(build_schema_gallery(odd))


def test_schema_gallery_refuses_bad_input(tmp_path):
    with pytest.raises(FigureError):
        draw_schema_gallery([], tmp_path / "x")
    with pytest.raises(FigureError):
        build_schema_gallery(schemas() * 5)
    with pytest.raises(FigureError):
        build_schema_gallery([("name", "not a presentation")])
    with pytest.raises(FigureError):
        build_schema_gallery([("name",)])


# ----------------------------------------------------------------------------------------
# 2. Column sums


def test_the_column_sum_records_hold_all_three_populations():
    records = column_records()
    float_sizes = [r["float_deviation"] for r in records]
    rational_sizes = [r["rational_deviation"] for r in records]
    assert any(d == 0.0 for d in float_sizes)
    assert any(0 < d < 1e-12 for d in float_sizes)
    assert any(d > 1e-6 for d in rational_sizes)
    assert any(r["rational_deviation"] == 0 for r in records)


def test_column_sums_figure_is_clean_and_deterministic(tmp_path):
    records = column_records()
    figure = build_column_sums(records)
    assert_clean_text(figure)
    labels = {t for t, _ in text_boxes(figure)}
    assert {"exactly 0", "rounding-size", "authored-size", "float64", "rational"} <= labels
    assert any(label.startswith("tolerance 1e-9") for label in labels)
    png = draw_column_sums(records, tmp_path / "sums")
    assert_figure(png)
    assert_deterministic(draw_column_sums, tmp_path, records)


def test_column_sums_places_exact_zeros_in_the_zero_band():
    records = [
        {
            "model": "m",
            "tensor": "A",
            "column": "c0",
            "float_deviation": 0.0,
            "rational_deviation": 0,
            "tolerance": 1e-9,
        },
        {
            "model": "m",
            "tensor": "A",
            "column": "c1",
            "float_deviation": 2.2e-16,
            "rational_deviation": Fraction(1, 10**30),
            "tolerance": 1e-9,
        },
    ]
    figure = build_column_sums(records)
    axes = figure.axes[0]
    offsets = [tuple(map(float, point)) for c in axes.collections for point in c.get_offsets()]
    xs = sorted(x for x, _ in offsets)
    zero_x = xs[0]
    assert xs[0] == xs[1] < -30  # both zero deviations sit in the band, left of every value
    assert xs[2] == pytest.approx(-30.0)  # exact rational 1e-30, not rounded to a float zero
    assert xs[3] == pytest.approx(math.log10(2.2e-16))
    assert zero_x < min(axes.get_xticks()[1:])


def test_column_sums_handles_single_population_and_many_tolerances(tmp_path):
    zeros = [
        {
            "model": "m",
            "tensor": "D",
            "column": "c",
            "float_deviation": 0.0,
            "rational_deviation": 0,
            "tolerance": 1e-6,
        },
    ]
    assert_figure(draw_column_sums(zeros, tmp_path / "zeros"))
    mixed = [
        {**zeros[0], "float_deviation": 1e-5, "rational_deviation": 1e-5, "tolerance": t}
        for t in (1e-9, 2.5e-6)
    ]
    figure = build_column_sums(mixed)
    assert {"tolerance 1e-9", "tolerance 2.5e-6"} <= {t for t, _ in text_boxes(figure)}
    assert_clean_text(figure)


def test_column_sums_refuses_bad_input(tmp_path):
    good = {
        "model": "m",
        "tensor": "A",
        "column": "c",
        "float_deviation": 0.0,
        "rational_deviation": 0,
        "tolerance": 1e-9,
    }
    with pytest.raises(FigureError):
        draw_column_sums([], tmp_path / "x")
    with pytest.raises(FigureError):
        draw_column_sums([{"model": "m"}], tmp_path / "x")
    with pytest.raises(FigureError):
        build_column_sums([{**good, "float_deviation": float("nan")}])
    with pytest.raises(FigureError):
        build_column_sums([{**good, "rational_deviation": "many"}])
    with pytest.raises(FigureError):
        build_column_sums([{**good, "tolerance": 0.0}])
    with pytest.raises(FigureError, match="must be a number"):
        build_column_sums([{**good, "tolerance": "small"}])
    with pytest.raises(FigureError, match="must be a number"):
        build_column_sums([{**good, "tolerance": None}])
    rows = [{**good, "tensor": f"T{i}"} for i in range(40)]
    with pytest.raises(FigureError):
        build_column_sums(rows)


# ----------------------------------------------------------------------------------------
# 3. Fibers


def test_fiber_data_has_the_expected_total():
    records, models = fiber_data()
    # Each column of A and the vector D is one of three grid laws: 3 * 3 * 3 models.
    assert models == 27 == sum(r["count"] for r in records)
    assert len(records) > 3 and max(r["count"] for r in records) > 1


def test_fibers_figure_is_clean_and_deterministic(tmp_path):
    records, models = fiber_data()
    figure = build_fibers(records)
    assert_clean_text(figure)
    labels = {t for t, _ in text_boxes(figure)}
    assert f"{models} models in {len(records)} fibers" in labels
    assert all(r["law"] in labels for r in records)
    png = draw_fibers(records, tmp_path / "fibers")
    assert_figure(png)
    assert_deterministic(draw_fibers, tmp_path, records)
    assert draw_fibers(list(reversed(records)), tmp_path / "rev").read_bytes() == png.read_bytes()


def test_fibers_header_is_singular_for_one_model_in_one_fiber():
    figure = build_fibers([{"law": "only", "count": 1}])
    assert "1 model in 1 fiber" in {t for t, _ in text_boxes(figure)}


def test_fibers_continue_in_columns_and_show_empty_fibers(tmp_path):
    many = [{"law": f"law {i:02d}", "count": (i * 7) % 11} for i in range(40)]
    figure = build_fibers(many)
    assert_clean_text(figure)
    assert len(figure.axes) == 3
    assert_figure(draw_fibers(many, tmp_path / "many"))
    assert_figure(draw_fibers([{"law": "only", "count": 0}], tmp_path / "empty"))


def test_fibers_refuse_bad_input(tmp_path):
    with pytest.raises(FigureError):
        draw_fibers([], tmp_path / "x")
    with pytest.raises(FigureError):
        draw_fibers([{"law": "a"}], tmp_path / "x")
    with pytest.raises(FigureError):
        build_fibers([{"law": "a", "count": -1}])
    with pytest.raises(FigureError):
        build_fibers([{"law": "a", "count": 1.5}])
    with pytest.raises(FigureError):
        build_fibers([{"law": "a", "count": True}])
    with pytest.raises(FigureError):
        build_fibers([{"law": "a", "count": 1}, {"law": "a", "count": 2}])
    with pytest.raises(FigureError):
        build_fibers([{"law": f"l{i}", "count": 1} for i in range(49)])
    with pytest.raises(FigureError):
        build_fibers(
            [{"law": "x" * 80, "count": 1}] * 1
            + [{"law": "y" * 80, "count": 1}] * 0
            + [{"law": "z" * 79 + str(i), "count": 1} for i in range(40)]
        )


# ----------------------------------------------------------------------------------------
# 4. Theory diagram


def test_theory_diagram_of_the_square_is_clean_and_deterministic(tmp_path):
    nodes, arrows = theory_square()
    figure = build_theory_diagram(nodes, arrows)
    assert_clean_text(figure)
    labels = {t for t, _ in text_boxes(figure)}
    assert {"evaluation", "extends", "prediction", "forget weights", "Mod", "27 models"} <= labels
    png = draw_theory_diagram(nodes, arrows, tmp_path / "square")
    assert_figure(png)
    assert_deterministic(draw_theory_diagram, tmp_path, nodes, arrows)


def test_theory_diagram_styles_are_distinguishable_without_color(tmp_path):
    nodes = [
        {"id": "a", "label": "A", "row": 0, "col": 0},
        {"id": "b", "label": "B", "row": 0, "col": 1},
    ]
    rendered = {}
    for style in plots.ARROW_STYLES:
        arrow = [{"source": "a", "target": "b", "label": "f", "style": style}]
        rendered[style] = draw_theory_diagram(nodes, arrow, tmp_path / style).read_bytes()
    assert len(set(rendered.values())) == 3
    figure = build_theory_diagram(
        nodes, [{"source": "a", "target": "b", "label": "f", "style": "reduct"}]
    )
    dashed = [p for p in figure.axes[0].patches if p.get_linestyle() != "-"]
    assert dashed


def test_theory_diagram_runs_parallel_arrows_side_by_side(tmp_path):
    nodes = [
        {"id": "a", "label": "A", "row": 0, "col": 0},
        {"id": "b", "label": "B", "row": 0, "col": 1},
    ]
    arrows = [
        {"source": "a", "target": "b", "label": "forth", "style": "interpretation"},
        {"source": "b", "target": "a", "label": "back", "style": "reduct"},
        {"source": "a", "target": "b", "label": "also", "style": "inclusion"},
    ]
    figure = build_theory_diagram(nodes, arrows)
    assert_clean_text(figure)
    assert_figure(draw_theory_diagram(nodes, arrows, tmp_path / "pair"))
    bare = build_theory_diagram(nodes, [])
    assert_clean_text(bare)


def test_theory_diagram_places_a_vertical_and_a_diagonal_arrow_cleanly():
    nodes = [
        {"id": "top", "label": "Top", "row": 0, "col": 0, "caption": "3 sequents"},
        {"id": "low", "label": "Low", "row": 1, "col": 0},
        {"id": "far", "label": "Far", "row": 1, "col": 1},
    ]
    arrows = [
        {"source": "top", "target": "low", "label": "down", "style": "interpretation"},
        {"source": "low", "target": "top", "label": "up", "style": "inclusion"},
        {"source": "top", "target": "far", "label": "slant", "style": "reduct"},
    ]
    assert_clean_text(build_theory_diagram(nodes, arrows))


def test_theory_diagram_refuses_an_arrow_that_passes_through_a_node():
    row = [{"id": name, "label": name, "row": 0, "col": c} for c, name in enumerate("abc")]
    column = [{"id": name, "label": name, "row": r, "col": 0} for r, name in enumerate("abc")]
    skip = {"label": "f", "style": "interpretation"}
    with pytest.raises(FigureError, match="passes through the node 'b'"):
        build_theory_diagram(row, [{"source": "a", "target": "c", **skip}])
    with pytest.raises(FigureError, match="passes through the node 'b'"):
        build_theory_diagram(column, [{"source": "c", "target": "a", **skip}])
    # Neighbors and arrows that miss the middle node are fine, in both directions.
    assert_clean_text(build_theory_diagram(row, [{"source": "a", "target": "b", **skip}]))
    assert_clean_text(build_theory_diagram(column, [{"source": "b", "target": "c", **skip}]))
    corner = [*row, {"id": "d", "label": "d", "row": 1, "col": 0}]
    assert_clean_text(build_theory_diagram(corner, [{"source": "d", "target": "c", **skip}]))
    # a diagonal arrow beside a node, and a column that no row-wise arrow reaches
    grid = [
        {"id": "p", "label": "p", "row": 0, "col": 0},
        {"id": "q", "label": "q", "row": 1, "col": 1},
        {"id": "r", "label": "r", "row": 1, "col": 0},
    ]
    assert_clean_text(build_theory_diagram(grid, [{"source": "p", "target": "q", **skip}]))


def test_the_crossing_test_clips_a_segment_against_a_box():
    box = (1.0, 1.0, 2.0, 2.0)
    assert plots._crosses((0.0, 1.5), (3.0, 1.5), box)  # horizontal, through
    assert not plots._crosses((0.0, 0.5), (3.0, 0.5), box)  # horizontal, below
    assert plots._crosses((1.5, 0.0), (1.5, 3.0), box)  # vertical, through
    assert not plots._crosses((0.5, 0.0), (0.5, 3.0), box)  # vertical, left of it
    assert plots._crosses((0.0, 0.0), (3.0, 3.0), box)  # diagonal, through
    assert not plots._crosses((0.0, 0.0), (0.8, 3.0), box)  # misses the corner
    assert not plots._crosses((0.0, 1.5), (0.9, 1.5), box)  # stops short


def test_theory_diagram_refuses_bad_input(tmp_path):
    a = {"id": "a", "label": "A", "row": 0, "col": 0}
    b = {"id": "b", "label": "B", "row": 0, "col": 1}
    arrow = {"source": "a", "target": "b", "label": "f", "style": "reduct"}
    with pytest.raises(FigureError):
        draw_theory_diagram([], [], tmp_path / "x")
    with pytest.raises(FigureError):
        build_theory_diagram([a, {**b, "id": "a"}], [])
    with pytest.raises(FigureError):
        build_theory_diagram([a, {**b, "col": 0}], [])
    with pytest.raises(FigureError):
        build_theory_diagram([a, b], [{**arrow, "target": "zzz"}])
    with pytest.raises(FigureError):
        build_theory_diagram([a, b], [{**arrow, "style": "wavy"}])
    with pytest.raises(FigureError):
        build_theory_diagram([a, b], [{**arrow, "target": "a"}])
    with pytest.raises(FigureError):
        build_theory_diagram([a, b], [{"source": "a"}])
    with pytest.raises(FigureError):
        build_theory_diagram([a, {**b, "row": -1}], [])
    tall = [{"id": f"n{i}", "label": "N", "row": i, "col": 0} for i in range(9)]
    with pytest.raises(FigureError):
        build_theory_diagram(tall, [])


# ----------------------------------------------------------------------------------------
# 5. Sequent families


def test_sequent_families_figure_is_clean_and_deterministic(tmp_path):
    records = family_records()
    assert {r["theory"] for r in records} == {"Law", "Stoch", "Fixed"}
    figure = build_sequent_families(records)
    assert_clean_text(figure)
    labels = {t for t, _ in text_boxes(figure)}
    families = {r["family"] for r in records}
    assert families <= labels and set(MODELS[:4]) <= labels
    # the total of a bar is written at its end
    law = sum(r["count"] for r in records if r["model"] == "markov_chain" and r["theory"] == "Law")
    assert str(law) in labels
    png = draw_sequent_families(records, tmp_path / "families")
    assert_figure(png)
    assert_deterministic(draw_sequent_families, tmp_path, records)


def test_sequent_families_keep_one_order_and_one_hatch_per_family():
    records = family_records()
    order = plots._family_order([r["family"] for r in records])
    assert order == [f for f in plots.FAMILY_ORDER if f in order]
    assert plots._family_order(["zeta", "unit", "alpha", "closure"]) == [
        "closure",
        "unit",
        "alpha",
        "zeta",
    ]
    figure = build_sequent_families(records)
    styles = {(p.get_hatch() or "", p.get_edgecolor()) for p in figure.axes[0].patches}
    assert len(styles) == len(order)  # every family has its own hatching and color pair


def test_sequent_families_give_eight_families_distinct_styles_and_refuse_a_ninth():
    def rows(count):
        return [
            {"model": "m", "theory": "T", "family": f"f{i}", "count": i + 1} for i in range(count)
        ]

    figure = build_sequent_families(rows(8))
    patches = figure.axes[0].patches
    assert len({(p.get_hatch() or "", tuple(p.get_edgecolor())) for p in patches}) == 8
    with pytest.raises(FigureError, match="at most 8 families"):
        build_sequent_families(rows(9))


def test_sequent_families_group_the_bars_of_a_model_that_returns():
    records = [
        {"model": "A", "theory": "x1", "family": "closure", "count": 3},
        {"model": "B", "theory": "y", "family": "closure", "count": 4},
        {"model": "A", "theory": "x2", "family": "closure", "count": 5},
    ]
    figure = build_sequent_families(records)
    figure.canvas.draw()
    axes = figure.axes[0]
    # Both bars of model A come first, then B, so the single "A" label is above both.
    assert [t.get_text() for t in axes.get_yticklabels()] == ["x1", "x2", "y"]
    assert assert_clean_text(figure) is None


def test_sequent_families_add_repeats_and_handle_unknown_families(tmp_path):
    records = [
        {"model": "m", "theory": "T", "family": "closure", "count": 3},
        {"model": "m", "theory": "T", "family": "closure", "count": 2},
        {"model": "m", "theory": "T", "family": "novel", "count": 1},
        {"model": "n", "theory": "T", "family": "novel", "count": 0},
    ]
    figure = build_sequent_families(records)
    assert_clean_text(figure)
    assert_figure(draw_sequent_families(records, tmp_path / "odd"))


def test_sequent_families_wrap_the_key_for_many_families():
    families = [f"family_number_{i}" for i in range(8)]
    records = [
        {"model": "m", "theory": "T", "family": f, "count": i + 1} for i, f in enumerate(families)
    ]
    assert_clean_text(build_sequent_families(records))


def test_sequent_families_refuse_bad_input(tmp_path):
    with pytest.raises(FigureError):
        draw_sequent_families([], tmp_path / "x")
    with pytest.raises(FigureError):
        draw_sequent_families([{"model": "m"}], tmp_path / "x")
    with pytest.raises(FigureError):
        build_sequent_families([{"model": "m", "theory": "t", "family": "f", "count": -2}])
    with pytest.raises(FigureError):
        build_sequent_families(
            [{"model": f"m{i}", "theory": "t", "family": "f", "count": 1} for i in range(30)]
        )
    with pytest.raises(FigureError):
        build_sequent_families([{"model": "m" * 90, "theory": "t" * 90, "family": "f", "count": 1}])


# ----------------------------------------------------------------------------------------
# 6. Crosswalk


def test_crosswalk_figure_counts_every_entry(tmp_path):
    records = crosswalk_records()
    total = sum(r["count"] for r in records)
    assert total == len(load_crosswalk().entries)
    figure = build_crosswalk(records)
    assert_clean_text(figure)
    labels = {t for t, _ in text_boxes(figure)}
    assert set(plots.RELATION_ORDER) <= labels and set(plots.KIND_ORDER) <= labels
    assert str(total) in labels
    png = draw_crosswalk(records, tmp_path / "crosswalk")
    assert_figure(png)
    assert_deterministic(draw_crosswalk, tmp_path, records)


def test_crosswalk_adds_repeats_and_places_unknown_values_last(tmp_path):
    records = [
        {"relation": "mirrors", "kind": "def", "count": 2},
        {"relation": "mirrors", "kind": "def", "count": 3},
        {"relation": "extends", "kind": "lemma", "count": 1},
        {"relation": None, "kind": None, "count": 0},
    ]
    figure = build_crosswalk(records)
    assert_clean_text(figure)
    labels = [t for t, _ in text_boxes(figure)]
    assert "5" in labels and "lemma" in labels and "extends" in labels
    assert_figure(draw_crosswalk(records, tmp_path / "odd"))


def test_crosswalk_refuses_bad_input(tmp_path):
    with pytest.raises(FigureError):
        draw_crosswalk([], tmp_path / "x")
    with pytest.raises(FigureError):
        draw_crosswalk([{"relation": "mirrors"}], tmp_path / "x")
    with pytest.raises(FigureError):
        build_crosswalk([{"relation": "mirrors", "kind": "def", "count": "two"}])
    many = [{"relation": f"r{i}", "kind": "def", "count": 1} for i in range(20)]
    with pytest.raises(FigureError):
        build_crosswalk(many)


# ----------------------------------------------------------------------------------------
# 7. Tying


def test_tying_records_decrease_with_each_hypothesis():
    records = tying_records()
    dims = [r["dimension"] for r in records]
    assert dims == sorted(dims, reverse=True) and dims[0] > dims[1] > dims[2] == 0


@pytest.mark.parametrize("name", MODELS)
def test_tying_figure_is_clean_and_deterministic(name, tmp_path):
    records = tying_records(name)
    figure = build_tying(records)
    assert_clean_text(figure)
    labels = {t for t, _ in text_boxes(figure)}
    assert {"before", str(records[0]["dimension"]), "0  (1 model)"} <= labels
    assert_figure(draw_tying(records, tmp_path / name))
    assert_deterministic(draw_tying, tmp_path, records)


TYING_TOO_WIDE = [
    {"hypothesis": "h" * 45, "dimension": 10**12, "models": 10**9},
    {"hypothesis": "b", "dimension": 5},
]


def test_tying_refuses_notes_wider_than_the_plot_instead_of_reversing_the_axis():
    with pytest.raises(FigureError, match="notes are too wide"):
        build_tying(TYING_TOO_WIDE)
    ok = build_tying([{"hypothesis": "h" * 20, "dimension": 10**12, "models": 10**9}])
    assert ok.axes[0].get_xlim()[1] > 10**12


def test_tying_measures_its_text_in_its_own_font_under_any_matplotlibrc(foreign_rc):
    """The layout limits do not move with the caller's matplotlib settings.

    The forty-five letter label fits beside the plot in the package's font, so the notes,
    not the label, are what the figure refuses, whatever font and hinting are in force.
    """
    with rc_context(foreign_rc), pytest.raises(FigureError, match="notes are too wide"):
        build_tying(TYING_TOO_WIDE)


def test_counts_may_be_numpy_integers():
    assert_clean_text(build_fibers([{"law": "a", "count": np.int64(3)}]))
    assert_clean_text(
        build_tying([{"hypothesis": "a", "dimension": np.int32(4), "models": np.int64(1)}])
    )
    with pytest.raises(FigureError):
        build_fibers([{"law": "a", "count": np.float64(3.0)}])


def test_tying_handles_a_zero_reference_and_refuses_bad_input(tmp_path):
    assert_figure(draw_tying([{"hypothesis": "none", "dimension": 0}], tmp_path / "zero"))
    with pytest.raises(FigureError):
        draw_tying([], tmp_path / "x")
    with pytest.raises(FigureError):
        draw_tying([{"hypothesis": "h"}], tmp_path / "x")
    with pytest.raises(FigureError):
        build_tying([{"hypothesis": "h", "dimension": -3}])
    with pytest.raises(FigureError):
        build_tying([{"hypothesis": "h", "dimension": 3, "models": "many"}])
    with pytest.raises(FigureError):
        build_tying([{"hypothesis": "h" * 120, "dimension": 3}])
    with pytest.raises(FigureError):
        build_tying([{"hypothesis": f"h{i}", "dimension": i} for i in range(40)])


# ----------------------------------------------------------------------------------------
# 8. String diagram gallery


def test_string_diagram_gallery_is_clean_and_deterministic(tmp_path):
    items = diagrams()
    figure = build_string_diagram_gallery(items)
    assert_clean_text(figure)
    labels = {t for t, _ in text_boxes(figure)}
    assert "(a) markov_chain" in labels and "(d) simple_mdp predicted" in labels
    png = draw_string_diagram_gallery(items, tmp_path / "strings")
    assert_figure(png)
    assert_deterministic(draw_string_diagram_gallery, tmp_path, items)


def test_string_diagram_gallery_covers_every_generator_and_a_single_panel(tmp_path):
    s, o = markov.Ty("S"), markov.Ty("O")
    full = (
        markov.Box("D", markov.Ty(), s)
        >> markov.Copy(s, 3)
        >> (markov.Box("A", s, o) @ markov.Swap(s, s))
        >> (markov.Id(o) @ markov.Discard(s) @ markov.Id(s))
    )
    items = [("all generators", full), ("identity", markov.Id(s @ o))]
    assert_clean_text(build_string_diagram_gallery(items))
    assert_figure(draw_string_diagram_gallery(items[:1], tmp_path / "one"))


def test_string_diagram_gallery_refuses_bad_input(tmp_path):
    s = markov.Ty("S")
    with pytest.raises(FigureError):
        draw_string_diagram_gallery([], tmp_path / "x")
    with pytest.raises(FigureError):
        build_string_diagram_gallery([("name", "not a diagram")])
    with pytest.raises(FigureError):
        build_string_diagram_gallery([("only a name",)])
    with pytest.raises(FigureError):
        build_string_diagram_gallery([("d", markov.Id(s))] * 13)
    wide = markov.Id(s @ s @ s @ s @ s @ s)
    with pytest.raises(FigureError):
        build_string_diagram_gallery([(f"very long caption number {i}", wide) for i in range(12)])


# ----------------------------------------------------------------------------------------
# Helpers and module hygiene


def test_scientific_labels_and_logarithms():
    assert plots._sci(1e-9) == "1e-9"
    assert plots._sci(2.5e-6) == "2.5e-6"
    assert plots._log10_abs(Fraction(1, 10**400)) == pytest.approx(-400)
    assert plots._log10_abs(0) is None and plots._log10_abs(Fraction(0)) is None
    assert plots._log10_abs(-100.0) == pytest.approx(2)


def test_a_page_refuses_a_height_beyond_the_ratio():
    figure, _ = plots._page(4.8)
    assert figure.get_figheight() == 4.8
    with pytest.raises(FigureError):
        plots._page(0.8 * FIG_WIDTH + 0.5)


def test_ordering_helpers_place_canonical_values_first():
    assert plots._ordered(["theorem", "x", "def", "x"], plots.KIND_ORDER) == ["def", "theorem", "x"]
    assert re.fullmatch(r"#[0-9a-f]{6}", plots._blend(0.5))
    assert plots._blend(0.0) == "#ffffff"


def test_module_never_touches_pyplot():
    source = Path(plots.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+matplotlib(\.pyplot| import pyplot)", source, re.M)
    assert ".show(" not in source
    assert not hasattr(plots, "plt")
