"""Publication figures for the categorical treatment of generative models.

Every function takes an output path, writes a PNG at 200 dpi and an SVG beside it, and
returns the PNG path. A path with another suffix is changed to ``.png`` and ``.svg``.
Figures are built on :class:`matplotlib.figure.Figure` directly, so no global plotting state
is touched and nothing is shown. Output is deterministic: the figure size is fixed by the
input, no timestamp, creator or software tag is written, SVG text is converted to paths, and SVG
element identifiers use a fixed hash salt. Figures are built under matplotlib's default
settings and saved under those defaults with this module's style on top, so a matplotlibrc or
style in force where the package runs changes neither the fonts the layout measures nor the
bytes written.

The style is one palette of five colors, sans-serif labels, direct labels in place of
legends, and a height never above 0.75 of the width so a figure fits a text block.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from pathlib import Path
from textwrap import fill
from typing import Any

import networkx as nx
from matplotlib import style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as CurvePath

from .category import Presentation
from .diagrams import schema_graph

INK = "#151515"
BLUE = "#393939"
OCHRE = "#797979"
RED = "#5e5e5e"
GRAY = "#dadada"
PALETTE: tuple[str, ...] = (INK, BLUE, OCHRE, RED, GRAY)
BLUE_TINT = "#e3e3e3"
RED_TINT = "#d3d3d3"
OCHRE_TINT = "#f1f1f1"
MUTED = "#585858"

FIG_WIDTH = 6.5
MAX_HEIGHT_RATIO = 0.75
DPI = 200
_RC: Any = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "svg.fonttype": "path",
    "svg.hashsalt": "categorical-gnn",
    "hatch.linewidth": 0.6,
    "axes.unicode_minus": False,
}


class FigureError(ValueError):
    """A figure's input does not have the documented shape."""


def _outputs(path: Path) -> tuple[Path, Path]:
    png = Path(path).with_suffix(".png")
    return png, png.with_suffix(".svg")


def _new_figure(width: float, height: float) -> tuple[Figure, FigureCanvasAgg]:
    """A figure of the given size, with height capped at the ratio to width."""
    height = min(height, MAX_HEIGHT_RATIO * width)
    figure = Figure(figsize=(width, height), dpi=100, facecolor="white")
    return figure, FigureCanvasAgg(figure)


def _styled[**P, R](build: Callable[P, R]) -> Callable[P, R]:
    """``build``, run under matplotlib's default settings.

    A text artist takes its font family and size from the settings in force when it is
    created, and a build measures text to lay the figure out. Under a caller's matplotlibrc
    (another font, no hinting) the measured boxes and the drawn text would both differ from
    the figure the package saves elsewhere. Every function that creates a figure's artists
    is wrapped with this, and :func:`_save` draws under the same defaults with :data:`_RC`
    on top.
    """

    @wraps(build)
    def styled(*args: P.args, **kwargs: P.kwargs) -> R:
        with style.context("default"):
            return build(*args, **kwargs)

    return styled


def _save(figure: Figure, path: Path) -> Path:
    png, svg = _outputs(path)
    png.parent.mkdir(parents=True, exist_ok=True)
    with style.context(["default", _RC]):
        figure.savefig(png, dpi=DPI, format="png", metadata={"Software": None})
        figure.savefig(svg, format="svg", metadata={"Date": None, "Creator": None})
    return png


def _canvas_axes(figure: Figure, margin: float = 0.02) -> Any:
    axes = figure.add_axes((margin, margin, 1 - 2 * margin, 1 - 2 * margin))
    axes.set_axis_off()
    return axes


# ----------------------------------------------------------------------------------------
# Schema drawing


def _is_apex(name: str) -> bool:
    return "-" in name


def schema_layout(presentation: Presentation) -> dict[str, tuple[float, float]]:
    """A deterministic layered layout of the schema graph.

    Acyclic graphs are layered by longest path from the sources, left to right, and each
    layer is ordered by a few sweeps of the barycenter heuristic. A cyclic graph is placed
    on a circle in object order. Coordinates have layers two units apart and rows one
    unit apart.
    """
    graph = schema_graph(presentation)
    simple = nx.DiGraph()
    simple.add_nodes_from(presentation.objects)
    simple.add_edges_from((u, v) for u, v in graph.edges() if u != v)
    if not nx.is_directed_acyclic_graph(simple):
        count = len(presentation.objects)
        return {
            name: (
                1.6 * math.cos(2 * math.pi * i / count),
                1.6 * math.sin(2 * math.pi * i / count),
            )
            for i, name in enumerate(presentation.objects)
        }
    layers = [list(generation) for generation in nx.topological_generations(simple)]
    rank = {name: i for i, name in enumerate(presentation.objects)}
    for layer in layers:
        layer.sort(key=rank.__getitem__)
    for sweep in range(6):
        indices = range(1, len(layers)) if sweep % 2 == 0 else range(len(layers) - 2, -1, -1)
        for k in indices:
            ref = layers[k - 1] if sweep % 2 == 0 else layers[k + 1]
            where = {name: i for i, name in enumerate(ref)}

            current = {name: i for i, name in enumerate(layers[k])}

            def center(
                name: str, where: dict[str, int] = where, current: dict[str, int] = current
            ) -> float:
                near = [
                    where[other]
                    for other in (*simple.predecessors(name), *simple.successors(name))
                    if other in where
                ]
                return sum(near) / len(near) if near else float(current[name])

            layers[k].sort(key=lambda name: (center(name), current[name]))
    layout: dict[str, tuple[float, float]] = {}
    for k, layer in enumerate(layers):
        for i, name in enumerate(layer):
            layout[name] = (2.0 * k, (len(layer) - 1) / 2 - i)
    return layout


def _reach(extent: Any, direction: tuple[float, float], pad: float) -> float:
    """Distance in points from a label center to its box edge along a direction."""
    half_w = extent.width / 2 * 0.72 + pad
    half_h = extent.height / 2 * 0.72 + pad
    ux, uy = abs(direction[0]), abs(direction[1])
    candidates = []
    if ux > 1e-9:
        candidates.append(half_w / ux)
    if uy > 1e-9:
        candidates.append(half_h / uy)
    return min(candidates) if candidates else 0.0


def _boxes_meet(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Whether two ``(x0, y0, x1, y1)`` boxes overlap with positive area."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _curve_point(
    p0: tuple[float, float], p2: tuple[float, float], rad: float, t: float
) -> tuple[float, float, float, float]:
    """A point and the unit normal on matplotlib's ``arc3`` curve with the given ``rad``.

    The curve is the quadratic Bezier from ``p0`` to ``p2`` whose control point is the
    midpoint moved by ``rad`` times the chord turned a quarter turn, which is how ``arc3``
    builds it. Coordinates are in whatever space the endpoints are given in.
    """
    dx, dy = p2[0] - p0[0], p2[1] - p0[1]
    cx, cy = (p0[0] + p2[0]) / 2 + rad * dy, (p0[1] + p2[1]) / 2 - rad * dx
    u = 1 - t
    x = u * u * p0[0] + 2 * u * t * cx + t * t * p2[0]
    y = u * u * p0[1] + 2 * u * t * cy + t * t * p2[1]
    tx = 2 * u * (cx - p0[0]) + 2 * t * (p2[0] - cx)
    ty = 2 * u * (cy - p0[1]) + 2 * t * (p2[1] - cy)
    norm = math.hypot(tx, ty) or 1.0
    return x, y, -ty / norm, tx / norm


#: Fractions along an arrow tried for its label, in order. The middle comes first and each
#: later entry moves the label nearer to one end, so arrows that share a target stagger.
LABEL_FRACTIONS: tuple[float, ...] = (0.5, 0.4, 0.6, 0.3, 0.7, 0.22, 0.78)


def _paint_schema(
    axes: Any,
    canvas: FigureCanvasAgg,
    presentation: Presentation,
    *,
    label_arrows: bool = False,
    label_apex: bool = False,
    node_size: float = 9.0,
    node_pad: float = 0.3,
    label_size: float = 7.0,
    apex_size: float = 4.0,
) -> list[Any]:
    """Paint a schema onto ``axes`` and return the arrow-label texts in drawing order.

    The axes must already have their final position and size, because label placement
    works in screen coordinates. Labels sit on the arrow they name, at the first fraction
    in :data:`LABEL_FRACTIONS` and then at the first side offset that keeps the label box
    clear of every node box, every apex dot and every label placed before it. When no
    candidate is clear, the one that crosses the fewest other arrows wins.
    """
    layout = schema_layout(presentation)
    xs = [x for x, _ in layout.values()]
    ys = [y for _, y in layout.values()]
    axes.set_xlim(min(xs) - 0.9, max(xs) + 0.9)
    axes.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
    renderer = canvas.get_renderer()  # type: ignore[no-untyped-call]
    extents: dict[str, Any] = {}
    apex_boxes: list[tuple[float, float, float, float]] = []
    to_screen = axes.transData.transform
    for name in presentation.objects:
        x, y = layout[name]
        if _is_apex(name):
            axes.plot([x], [y], "o", ms=apex_size, color=GRAY, mec=MUTED, mew=0.6, zorder=3)
            sx, sy = to_screen((x, y))
            reach = apex_size * 100 / 72 / 2 + 1
            apex_boxes.append((sx - reach, sy - reach, sx + reach, sy + reach))
            if label_apex:
                axes.annotate(
                    name,
                    (x, y),
                    (0, -8),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=6.5,
                    color=MUTED,
                )
            continue
        text = axes.text(
            x,
            y,
            name,
            ha="center",
            va="center",
            fontsize=node_size,
            color=INK,
            zorder=4,
            bbox={"boxstyle": f"round,pad={node_pad}", "fc": BLUE_TINT, "ec": BLUE, "lw": 0.8},
        )
        extents[name] = text.get_window_extent(renderer)
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for arrow in presentation.arrows:
        groups[arrow.source, arrow.target].append(arrow.name)
    curves: list[tuple[str, tuple[float, float], tuple[float, float], float, bool]] = []
    tips: dict[str, list[tuple[float, float]]] = {}
    loops: list[tuple[str, float, float]] = []
    for (source, target), names in groups.items():
        for index, name in enumerate(names):
            (x0, y0), (x1, y1) = layout[source], layout[target]
            if source == target:
                loop = CurvePath(
                    [
                        (x0 - 0.12, y0 + 0.14),
                        (x0 - 0.45, y0 + 0.85),
                        (x0 + 0.45, y0 + 0.85),
                        (x0 + 0.12, y0 + 0.14),
                    ],
                    [CurvePath.MOVETO, CurvePath.CURVE4, CurvePath.CURVE4, CurvePath.CURVE4],
                )
                axes.add_patch(
                    FancyArrowPatch(
                        path=loop, arrowstyle="-|>", mutation_scale=8, color=INK, lw=0.9, zorder=2
                    )
                )
                loops.append((name, x0, y0 + 0.85))
                continue
            sx, sy = to_screen((x0, y0))
            tx, ty = to_screen((x1, y1))
            norm = math.hypot(tx - sx, ty - sy)
            direction = ((tx - sx) / norm, (ty - sy) / norm)
            shrink_a = _reach(extents[source], direction, 3) if source in extents else 3.0
            shrink_b = _reach(extents[target], direction, 3) if target in extents else 3.0
            skip = abs(x1 - x0) > 2.01
            bow = (index - (len(names) - 1) / 2) * 0.28 - (0.25 if skip else 0.0)
            apex_arrow = _is_apex(source)
            axes.add_patch(
                FancyArrowPatch(
                    (x0, y0),
                    (x1, y1),
                    arrowstyle="-|>",
                    mutation_scale=8,
                    color=MUTED if apex_arrow else INK,
                    lw=0.7 if apex_arrow else 0.95,
                    connectionstyle=f"arc3,rad={bow}",
                    shrinkA=shrink_a,
                    shrinkB=shrink_b,
                    zorder=2,
                )
            )
            curves.append((name, (sx, sy), (tx, ty), bow, apex_arrow))
            tips[name] = [
                (sx + direction[0] * shrink_a, sy + direction[1] * shrink_a),
                (tx - direction[0] * shrink_b, ty - direction[1] * shrink_b),
            ]
    texts: list[Any] = []
    if not label_arrows:
        return texts
    node_boxes = [(e.x0 - 3, e.y0 - 3, e.x1 + 3, e.y1 + 3) for e in extents.values()]
    samples = {
        name: [_curve_point(p0, p2, rad, k / 60)[:2] for k in range(1, 60)]
        for name, p0, p2, rad, _ in curves
    }
    placed: list[tuple[float, float, float, float]] = []
    inverse = axes.transData.inverted().transform

    def place(text: Any, candidates: list[tuple[float, float]], own: str | None) -> None:
        extent = text.get_window_extent(renderer)
        half_w, half_h = extent.width / 2 + 2, extent.height / 2 + 2
        best: tuple[float, tuple[float, float]] | None = None
        for cx, cy in candidates:
            box = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)
            cost = 0.0
            if any(_boxes_meet(box, other) for other in (*node_boxes, *apex_boxes, *placed)):
                cost += 1000.0
            for tip_x, tip_y in tips.get(own or "", []):
                if box[0] - 16 < tip_x < box[2] + 16 and box[1] - 8 < tip_y < box[3] + 8:
                    cost += 50.0
            for name, points in samples.items():
                if name != own:
                    cost += sum(
                        1 for px, py in points if box[0] < px < box[2] and box[1] < py < box[3]
                    )
            if best is None or cost < best[0]:
                best = (cost, (cx, cy))
        assert best is not None
        cx, cy = best[1]
        text.set_position(tuple(inverse((cx, cy))))
        placed.append((cx - half_w, cy - half_h, cx + half_w, cy + half_h))
        texts.append(text)

    def new_text(name: str, va: str = "center") -> Any:
        return axes.text(
            0,
            0,
            name,
            ha="center",
            va=va,
            fontsize=label_size,
            color=INK,
            gid="arrow-label",
            zorder=5,
            bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none"},
        )

    for name, p0, p2, rad, apex_arrow in curves:
        if apex_arrow:
            continue
        text = new_text(name)
        extent = text.get_window_extent(renderer)
        candidates: list[tuple[float, float]] = []
        for t in LABEL_FRACTIONS:
            x, y, _, _ = _curve_point(p0, p2, rad, t)
            candidates.append((x, y))
        for t in LABEL_FRACTIONS:
            x, y, nx, ny = _curve_point(p0, p2, rad, t)
            lift = abs(nx) * extent.width / 2 + abs(ny) * extent.height / 2 + 4
            candidates.append((x + nx * lift, y + ny * lift))
            candidates.append((x - nx * lift, y - ny * lift))
        place(text, candidates, name)
    for name, x, y in loops:
        text = new_text(name, va="bottom")
        sx, sy = to_screen((x, y))
        extent = text.get_window_extent(renderer)
        place(text, [(sx, sy + 3 + extent.height / 2 + 7 * k) for k in range(4)], None)
    return texts


@_styled
def build_schema_figure(
    presentation: Presentation, *, label_arrows: bool = False, label_apex: bool = False
) -> Figure:
    """The figure of :func:`draw_schema`, before it is written to disk."""
    layout = schema_layout(presentation)
    rows: defaultdict[float, int] = defaultdict(int)
    for x, _ in layout.values():
        rows[x] += 1
    tall = max(rows.values(), default=1)
    figure, canvas = _new_figure(FIG_WIDTH, 0.62 * tall + 1.1)
    axes = _canvas_axes(figure)
    _paint_schema(axes, canvas, presentation, label_arrows=label_arrows, label_apex=label_apex)
    return figure


def draw_schema(
    presentation: Presentation,
    path: Path,
    *,
    label_arrows: bool = False,
    label_apex: bool = False,
) -> Path:
    """Draw a connection schema as a node-link diagram.

    Ordinary objects are labeled boxes. Span apex objects, whose names contain ``-`` and
    which stand for undirected connections, are small light dots with arrows to their two
    ends. Parallel arrows bow apart, a loop is drawn above its object, and an arrow that
    skips a layer bows to keep clear of the layer between. Arrow names are written only
    when ``label_arrows`` is set, and apex names only when ``label_apex`` is set. Arrow
    labels sit on their arrows at staggered fractions (see :data:`LABEL_FRACTIONS`) so that
    labels of arrows sharing a target, and labels near nodes, do not collide.
    """
    return _save(
        build_schema_figure(presentation, label_arrows=label_arrows, label_apex=label_apex), path
    )


# ----------------------------------------------------------------------------------------
# Theory tower


@_styled
def draw_theory_tower(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Draw a left to right tower of theories, such as Arch, Stoch and Fixed.

    ``rows`` is a list of dictionaries in tower order. Keys:

    * ``name`` (str, required): the theory name written in its box.
    * ``sequents`` (int, required): the number of sequents. A bar under the box is scaled
      to the largest count among the rows.
    * ``models`` (int or None, optional): the number of models found by enumeration,
      written under the sequent count when given.
    * ``via`` (str, optional): the label of the arrow from the previous theory, such as
      the sequents added.
    """
    if not rows:
        raise FigureError("a tower needs at least one theory")
    for row in rows:
        if "name" not in row or "sequents" not in row:
            raise FigureError("each tower row needs a name and a sequents count")
    count = len(rows)
    figure, _ = _new_figure(FIG_WIDTH, 2.5)
    axes = _canvas_axes(figure)
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    slot = 1.0 / count
    width = min(0.22, slot * 0.58)
    peak = max(int(row["sequents"]) for row in rows) or 1
    for i, row in enumerate(rows):
        center = slot * (i + 0.5)
        left = center - width / 2
        axes.add_patch(
            FancyBboxPatch(
                (left, 0.42),
                width,
                0.34,
                boxstyle="round,pad=0.004,rounding_size=0.02",
                fc=BLUE_TINT,
                ec=BLUE,
                lw=1.0,
            )
        )
        axes.text(
            center,
            0.66,
            str(row["name"]),
            ha="center",
            va="center",
            fontsize=11,
            color=INK,
            fontweight="bold",
        )
        axes.text(
            center,
            0.55,
            f"{int(row['sequents'])} sequents",
            ha="center",
            va="center",
            fontsize=9,
            color=INK,
        )
        models = row.get("models")
        if models is not None:
            axes.text(
                center,
                0.47,
                f"{int(models)} model{'' if int(models) == 1 else 's'}",
                ha="center",
                va="center",
                fontsize=9,
                color=OCHRE,
                fontweight="bold",
            )
        bar = width * int(row["sequents"]) / peak
        axes.add_patch(Rectangle((left, 0.30), width, 0.035, fc=GRAY, ec="none"))
        axes.add_patch(Rectangle((left, 0.30), bar, 0.035, fc=BLUE, ec="none"))
        if i > 0:
            previous = slot * (i - 0.5) + width / 2
            axes.add_patch(
                FancyArrowPatch(
                    (previous + 0.012, 0.59),
                    (left - 0.012, 0.59),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color=INK,
                    lw=1.1,
                )
            )
            via = row.get("via")
            if via:
                axes.text(
                    (previous + left) / 2,
                    0.64,
                    fill(str(via), 12),
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=MUTED,
                )
    return _save(figure, path)


# ----------------------------------------------------------------------------------------
# Law checks


@_styled
def draw_law_checks(table: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Draw a pass and fail matrix of rows against columns.

    ``table`` is a list of records with the keys ``model`` (the row label), ``column``
    (the column label) and ``passed`` (a bool). Rows and columns keep first-seen order. A
    pair with no record is left empty. Pass is a shaded cell with a check mark and fail is a
    second shade with a cross, so color is never the only signal.
    """
    if not table:
        raise FigureError("a law-check matrix needs at least one record")
    models: dict[str, None] = {}
    columns: dict[str, None] = {}
    cells: dict[tuple[str, str], bool] = {}
    for record in table:
        if not {"model", "column", "passed"} <= set(record):
            raise FigureError("each record needs model, column and passed")
        models.setdefault(str(record["model"]))
        columns.setdefault(str(record["column"]))
        cells[str(record["model"]), str(record["column"])] = bool(record["passed"])
    n_rows, n_cols = len(models), len(columns)
    tilt = n_cols > 4 or max(len(c) for c in columns) > 12
    top = 0.2 if not tilt else 0.34
    left = min(0.42, 0.0115 * max(len(m) for m in models) + 0.05)
    figure, _ = _new_figure(FIG_WIDTH, 0.42 * n_rows + 1.3 + (0.5 if tilt else 0.0))
    axes = figure.add_axes((left, 0.04, 1 - left - 0.03, 1 - top - 0.04))
    axes.set_xlim(0, n_cols)
    axes.set_ylim(n_rows, 0)
    axes.set_axis_off()
    for r, model in enumerate(models):
        axes.text(-0.08, r + 0.5, model, ha="right", va="center", fontsize=9, color=INK)
        for c, column in enumerate(columns):
            outcome = cells.get((model, column))
            if outcome is None:
                face, edge, glyph, ink = "white", GRAY, "", MUTED
            elif outcome:
                face, edge, glyph, ink = BLUE_TINT, BLUE, "✓", BLUE
            else:
                face, edge, glyph, ink = RED_TINT, RED, "✗", RED
            axes.add_patch(Rectangle((c + 0.04, r + 0.06), 0.92, 0.88, fc=face, ec=edge, lw=0.8))
            if glyph:
                axes.text(
                    c + 0.5,
                    r + 0.5,
                    glyph,
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=ink,
                    fontweight="bold",
                )
    for c, column in enumerate(columns):
        if tilt:
            axes.text(
                c + 0.4,
                -0.12,
                column,
                ha="left",
                va="bottom",
                rotation=35,
                rotation_mode="anchor",
                fontsize=8.5,
                color=INK,
            )
        else:
            axes.text(c + 0.5, -0.12, column, ha="center", va="bottom", fontsize=9, color=INK)
    axes.set_clip_on(False)
    return _save(figure, path)


# ----------------------------------------------------------------------------------------
# String diagrams


def _atom_names(ty: Any) -> list[str]:
    return [ob.name for ob in ty.inside]


def _curve(axes: Any, x0: float, y0: float, x1: float, y1: float) -> None:
    """A wire from one point to another with vertical tangents at both ends."""
    if abs(x1 - x0) < 1e-9:
        axes.plot([x0, x1], [y0, y1], color=INK, lw=1.1, solid_capstyle="round", zorder=1)
        return
    mid = (y0 + y1) / 2
    path = CurvePath(
        [(x0, y0), (x0, mid), (x1, mid), (x1, y1)],
        [CurvePath.MOVETO, CurvePath.CURVE4, CurvePath.CURVE4, CurvePath.CURVE4],
    )
    axes.add_patch(FancyArrowPatch(path=path, arrowstyle="-", color=INK, lw=1.1, zorder=1))


class _DiagramMetrics:
    """Sizes of a string diagram in layout units: wires, layers and the two spans."""

    def __init__(self, diagram: Any) -> None:
        self.inside = list(diagram.inside)
        self.dom, self.cod = _atom_names(diagram.dom), _atom_names(diagram.cod)
        widths = [len(self.dom)]
        for layer in self.inside:
            widths.append(widths[-1] - len(layer[1].dom) + len(layer[1].cod))
        self.widths = widths
        self.wide = max(1, *widths)
        self.x_span = self.wide - 1 + 1.8
        self.y_span = len(self.inside) * BAND + 2 * TOP_PAD + 0.3


TOP_PAD, BAND = 0.45, 1.1


@_styled
def draw_string_diagram(diagram: Any, path: Path) -> Path:
    """Draw a DisCoPy Markov diagram from its layers.

    Time runs downward. Boxes are labeled rectangles, a copy is a dot with branches, a
    discard is a short bar that ends its wire, and a swap is a crossing. Wires that must
    move sideways bend above or below the box so no wire passes through a box. The domain
    wire types are written above the diagram and the codomain types below. DisCoPy's own
    ``draw`` is not used, so the style and the bytes are under this module's control.
    """
    metrics = _DiagramMetrics(diagram)
    scale = min(0.95, FIG_WIDTH / metrics.x_span, 4.8 / metrics.y_span)
    width = max(metrics.x_span * scale, metrics.y_span * scale / MAX_HEIGHT_RATIO, 2.2)
    figure, _ = _new_figure(width, metrics.y_span * scale)
    axes = _canvas_axes(figure, margin=0.0)
    _paint_string_diagram(axes, metrics, half=width / (2 * scale))
    return _save(figure, path)


def _paint_string_diagram(
    axes: Any,
    metrics: _DiagramMetrics,
    *,
    half: float,
    layer_room: int | None = None,
    head_room: float = 0.0,
    name_size: float = 8.0,
    box_size: float = 10.0,
) -> None:
    """Paint the layers of a diagram onto ``axes``, centered, ``half`` units either side.

    ``layer_room`` is the number of layers the vertical range must hold, so that several
    diagrams of different depth can share one vertical scale and start at the same height.
    ``head_room`` adds layout units above the diagram for the domain wire names, which a
    small scale would otherwise clip.
    """
    inside, dom, cod, widths, wide = (
        metrics.inside,
        metrics.dom,
        metrics.cod,
        metrics.widths,
        metrics.wide,
    )
    top_pad, band = TOP_PAD, BAND
    room = len(inside) if layer_room is None else layer_room
    center = (wide - 1) / 2
    axes.set_xlim(center - half, center + half)
    axes.set_ylim(-room * band - top_pad - 0.15, top_pad + 0.15 + head_room)
    for i, name in enumerate(dom):
        axes.text(i, top_pad - 0.1, name, ha="center", va="bottom", fontsize=name_size, color=MUTED)
    for k, layer in enumerate(inside):
        before, box = len(layer[0]), layer[1]
        wd, wc = len(box.dom), len(box.cod)
        after = widths[k] - before - wd
        y_top = -k * band
        y_a, y_b, y_bottom = y_top - 0.3, y_top - 0.8, y_top - band
        for i in range(before):
            _curve(axes, i, y_top, i, y_bottom)
        for j in range(after):
            old, new = before + wd + j, before + wc + j
            mid = before + max(wd, wc) + j
            _curve(axes, old, y_top, mid, y_a)
            _curve(axes, mid, y_a, mid, y_b)
            _curve(axes, mid, y_b, new, y_bottom)
        kind = type(box).__name__
        if kind == "Swap":
            cut = len(box.left)
            for i in range(wd):
                target = i + len(box.right) if i < cut else i - cut
                _curve(axes, before + i, y_top, before + target, y_bottom)
        elif kind in ("Copy", "Discard") and wd == 1:
            dot_y = (y_a + y_b) / 2
            _curve(axes, before, y_top, before, dot_y)
            if wc == 0:
                axes.plot([before - 0.16, before + 0.16], [dot_y, dot_y], color=INK, lw=1.6)
            else:
                axes.plot([before], [dot_y], "o", ms=4.5, color=INK, zorder=3)
                for j in range(wc):
                    _curve(axes, before, dot_y, before + j, y_bottom)
        else:
            lo = before - 0.36
            hi = before + max(wd, wc, 1) - 1 + 0.36
            axes.add_patch(
                FancyBboxPatch(
                    (lo, y_b),
                    hi - lo,
                    y_a - y_b,
                    boxstyle="round,pad=0,rounding_size=0.07",
                    fc=BLUE_TINT,
                    ec=BLUE,
                    lw=1.0,
                    zorder=3,
                )
            )
            axes.text(
                (lo + hi) / 2,
                (y_a + y_b) / 2,
                str(box.name),
                ha="center",
                va="center",
                fontsize=box_size,
                color=INK,
                zorder=4,
            )
            for i in range(wd):
                _curve(axes, before + i, y_top, before + i, y_a)
            for j in range(wc):
                _curve(axes, before + j, y_b, before + j, y_bottom)
    bottom = -len(inside) * band
    for i, name in enumerate(cod):
        axes.text(i, bottom - 0.1, name, ha="center", va="top", fontsize=name_size, color=MUTED)
