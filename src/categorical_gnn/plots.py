"""Result plots and diagrams for the categorical treatment of generative models.

The functions here share the conventions of :mod:`categorical_gnn.figures`: each ``draw_*``
function takes an output path, writes a PNG at 200 dpi and an SVG beside it, and returns the
PNG path. Each has a ``build_*`` partner that returns the unsaved
:class:`matplotlib.figure.Figure`, which is how the tests measure label boxes. Output is
byte-deterministic and nothing is shown.

The plotting functions compute nothing scientific. Callers pass plain data (lists of
dictionaries and sequences, documented in each docstring) that they have already computed,
and the functions only arrange it. The figures are for a printed page about 6.5 inches wide:
no text is smaller than 7 pt, no figure carries a title (the caption does), every categorical
distinction has a cue besides color (marker shape, hatching, line style or a printed number),
and labels sit next to what they name in place of legends where that is possible.
"""

from __future__ import annotations

import math
import numbers
from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as CurvePath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Affine2D, blended_transform_factory

from .category import Presentation
from .figures import (
    BLUE,
    BLUE_TINT,
    FIG_WIDTH,
    GRAY,
    INK,
    MAX_HEIGHT_RATIO,
    MUTED,
    OCHRE,
    OCHRE_TINT,
    RED,
    RED_TINT,
    FigureError,
    _canvas_axes,
    _DiagramMetrics,
    _new_figure,
    _paint_schema,
    _paint_string_diagram,
    _save,
    _styled,
    schema_layout,
)

#: The canonical order of sequent families. A family not listed follows, in name order.
FAMILY_ORDER: tuple[str, ...] = (
    "closure",
    "distinct",
    "table",
    "holds",
    "fails",
    "nonneg",
    "unit",
    "fix",
)
#: The canonical order of crosswalk relations; a missing relation is "no Lean counterpart".
RELATION_ORDER: tuple[str, ...] = (
    "mirrors",
    "instance-checks",
    "corresponds",
    "no Lean counterpart",
)
#: The canonical order of crosswalk kinds; a missing kind is "none".
KIND_ORDER: tuple[str, ...] = ("structure", "def", "theorem", "instance", "none")
#: The arrow styles :func:`draw_theory_diagram` accepts.
ARROW_STYLES: tuple[str, ...] = ("inclusion", "interpretation", "reduct")

_MAX_HEIGHT = MAX_HEIGHT_RATIO * FIG_WIDTH
_STRONG = (BLUE, OCHRE, RED, INK)
_TINT = (BLUE_TINT, OCHRE_TINT, RED_TINT, GRAY)
_HATCHES = ("", "///", "\\\\\\", "xxx", "...", "---", "|||", "+++")


# ----------------------------------------------------------------------------------------
# Shared helpers


def _records(
    records: Sequence[Mapping[str, Any]], keys: Sequence[str], what: str
) -> list[Mapping[str, Any]]:
    """The records, checked to be non-empty mappings that carry every key."""
    rows = list(records)
    if not rows:
        raise FigureError(f"{what} needs at least one record")
    for row in rows:
        if not isinstance(row, Mapping) or not set(keys) <= set(row):
            raise FigureError(f"each {what} record needs the keys {', '.join(keys)}")
    return rows


def _count(value: Any, what: str) -> int:
    """A non-negative integer count, or a :class:`FigureError`."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise FigureError(f"{what} must be a non-negative integer, got {value!r}")
    return int(value)


def _measure(
    figure: Figure, canvas: FigureCanvasAgg, text: str, size: float, **style: Any
) -> tuple[float, float]:
    """The width and height in inches that ``text`` takes at ``size`` points."""
    artist = figure.text(0, 0, text, fontsize=size, **style)
    box = artist.get_window_extent(canvas.get_renderer())  # type: ignore[no-untyped-call]
    artist.remove()
    return box.width / figure.dpi, box.height / figure.dpi


def _page(height: float) -> tuple[Figure, FigureCanvasAgg]:
    """A page of the standard width; a figure that would be too tall is refused."""
    if height > _MAX_HEIGHT + 1e-9:
        raise FigureError("the figure would be taller than the page allows; give it less data")
    return _new_figure(FIG_WIDTH, height)


def _axes_in(
    figure: Figure, height: float, left: float, bottom: float, width: float, tall: float
) -> Any:
    """Axes placed by inches from the lower left corner of a page ``height`` inches tall."""
    return figure.add_axes((left / FIG_WIDTH, bottom / height, width / FIG_WIDTH, tall / height))


def _style_axes(axes: Any) -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(MUTED)
        axes.spines[side].set_linewidth(0.8)
    axes.tick_params(colors=INK, labelsize=8, length=3, width=0.6)
    axes.set_axisbelow(True)


def _letter(index: int) -> str:
    return f"({chr(ord('a') + index)})"


def _sci(value: float) -> str:
    """A short plain-text scientific form such as ``1e-9`` or ``2.5e-5``."""
    mantissa, _, exponent = f"{value:.1e}".partition("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent)}"


# ----------------------------------------------------------------------------------------
# 1. Schema gallery


def _gallery_grid(count: int) -> int:
    """The number of columns for a gallery of ``count`` panels."""
    if count <= 3:
        return count
    if count == 4:
        return 2
    if count <= 9:
        return 3
    return 4 if count <= 16 else 5


@_styled
def build_schema_gallery(presentations: Sequence[tuple[str, Presentation]]) -> Figure:
    """The figure of :func:`draw_schema_gallery`, before it is written to disk."""
    items = list(presentations)
    if not items:
        raise FigureError("a schema gallery needs at least one presentation")
    if len(items) > 20:
        raise FigureError("a schema gallery holds at most 20 panels")
    for entry in items:
        if (
            not isinstance(entry, tuple)
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or not isinstance(entry[1], Presentation)
        ):
            raise FigureError("each gallery entry is a (name, Presentation) pair")
    tall = 1
    for _, presentation in items:
        layers: defaultdict[float, int] = defaultdict(int)
        for x, _ in schema_layout(presentation).values():
            layers[x] += 1
        tall = max(tall, *layers.values())
    need = 0.17 * tall + 0.5
    cols = _gallery_grid(len(items))
    # A tall schema needs room for its rows, so use wider rows of panels when that helps
    # and the panels stay wide enough for their labels.
    for wider in range(cols, 6):
        if _MAX_HEIGHT / math.ceil(len(items) / wider) >= need and FIG_WIDTH / wider >= 1.6:
            cols = wider
            break
    rows = math.ceil(len(items) / cols)
    panel_w = FIG_WIDTH / cols
    head = 0.24
    panel_h = min(max(1.3, 0.19 * tall + 0.55), _MAX_HEIGHT / rows)
    height = rows * panel_h
    figure, canvas = _page(height)
    for index, (name, presentation) in enumerate(items):
        row, col = divmod(index, cols)
        left, top = col * panel_w, height - row * panel_h
        figure.text(
            (left + 0.08) / FIG_WIDTH,
            (top - 0.05) / height,
            name,
            ha="left",
            va="top",
            fontsize=8,
            fontweight="bold",
            color=INK,
        )
        axes = _axes_in(
            figure, height, left + 0.05, top - panel_h + 0.04, panel_w - 0.1, panel_h - head - 0.06
        )
        axes.set_axis_off()
        _paint_schema(axes, canvas, presentation, node_size=7.0, node_pad=0.2, apex_size=3.0)
    return figure


def draw_schema_gallery(presentations: Sequence[tuple[str, Presentation]], path: Path) -> Path:
    """Draw connection schemas as small multiples, one panel per model.

    ``presentations`` is a sequence of ``(name, Presentation)`` pairs. The name is written
    as the panel label. Each panel uses the layout and visual grammar of
    :func:`categorical_gnn.figures.draw_schema`: ordinary objects are labeled boxes, span
    apex objects are small pale dots, and arrow names are not written. The grid has one
    to five columns, chosen from the panel count, and up to 20 panels are accepted. All
    panels share one font size, 7 pt. An empty sequence or a malformed entry raises
    :class:`~categorical_gnn.figures.FigureError`.
    """
    return _save(build_schema_gallery(presentations), path)


# ----------------------------------------------------------------------------------------
# 2. Column sums


def _log10_abs(value: Any) -> float | None:
    """``log10 |value|``, or ``None`` for an exact zero. A Fraction is not rounded first."""
    if isinstance(value, Fraction):
        if value == 0:
            return None
        return math.log10(abs(value.numerator)) - math.log10(value.denominator)
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise FigureError(f"a deviation must be a number, got {value!r}") from error
    if not math.isfinite(number):
        raise FigureError(f"a deviation must be finite, got {value!r}")
    return None if number == 0 else math.log10(abs(number))


def _tick_label(exponent: int) -> str:
    return f"$10^{{{exponent}}}$"


@_styled
def build_column_sums(records: Sequence[Mapping[str, Any]]) -> Figure:
    """The figure of :func:`draw_column_sums`, before it is written to disk."""
    rows = _records(
        records,
        ("model", "tensor", "column", "float_deviation", "rational_deviation", "tolerance"),
        "column-sum",
    )
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["model"]), str(row["tensor"])), []).append(row)
    tolerances: list[float] = []
    for row in rows:
        try:
            tolerance = float(row["tolerance"])
        except (TypeError, ValueError) as error:
            raise FigureError(f"a tolerance must be a number, got {row['tolerance']!r}") from error
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise FigureError("a tolerance must be a positive number")
        if tolerance not in tolerances:
            tolerances.append(tolerance)
    tolerances.sort()
    logs: list[list[tuple[float | None, float | None]]] = []
    for members in groups.values():
        logs.append(
            [
                (_log10_abs(m["float_deviation"]), _log10_abs(m["rational_deviation"]))
                for m in members
            ]
        )
    positive = [v for group in logs for pair in group for v in pair if v is not None]
    tol_logs = [math.log10(t) for t in tolerances]
    low = min([*positive, -16.0])
    high = max([*positive, *tol_logs, -4.0])
    zero_x = math.floor(low / 4) * 4 - 5.0
    x_min, x_max = zero_x - 1.3, high + 0.9
    n = len(groups)
    labels = [f"{model} {tensor}, n={len(groups[model, tensor])}" for model, tensor in groups]
    probe_fig, probe_canvas = _new_figure(FIG_WIDTH, 2)
    label_w = max(_measure(probe_fig, probe_canvas, text, 8)[0] for text in labels)
    left, right, top, bottom = label_w + 0.25, 0.95, 0.8, 0.7
    pitch = min(0.38, (_MAX_HEIGHT - top - bottom) / n)
    if pitch < 0.2:
        raise FigureError("too many model and tensor rows for one column-sum figure")
    plot_h = max(0.9, n * pitch)
    height = plot_h + top + bottom
    figure, _ = _page(height)
    axes = _axes_in(figure, height, left, bottom, FIG_WIDTH - left - right, plot_h)
    _style_axes(axes)
    axes.set_xlim(x_min, x_max)
    axes.set_ylim(n - 0.5, -0.5)
    axes.axvspan(zero_x - 0.9, zero_x + 0.9, color=GRAY, alpha=0.55, lw=0, zorder=0)
    ticks = list(range(math.ceil(low / 4) * 4, int(high // 4) * 4 + 1, 4))
    for tick in ticks:
        axes.axvline(tick, color=GRAY, lw=0.5, zorder=0)
    axes.set_xticks([zero_x, *ticks])
    axes.set_xticklabels(["0", *(_tick_label(t) for t in ticks)])
    axes.set_yticks(range(n))
    axes.set_yticklabels(labels)
    axes.tick_params(axis="y", length=0)
    axes.set_xlabel("|column sum - 1|, left-folded", fontsize=8, color=INK)
    for index, group in enumerate(logs):
        fx = [zero_x if f is None else f for f, _ in group]
        rx = [zero_x if r is None else r for _, r in group]
        axes.scatter(
            fx,
            [index - 0.2] * len(fx),
            s=20,
            marker="o",
            facecolor=BLUE,
            edgecolor=INK,
            linewidth=0.4,
            alpha=0.7,
            zorder=3,
        )
        axes.scatter(
            rx,
            [index + 0.2] * len(rx),
            s=26,
            marker="D",
            facecolor="white",
            edgecolor=OCHRE,
            linewidth=1.0,
            alpha=0.9,
            zorder=3,
        )
    for where in tol_logs:
        axes.axvline(where, color=RED, lw=1.0, ls=(0, (4, 2.5)), zorder=2)
    for k, (tol, where) in enumerate(zip(tolerances, tol_logs, strict=True)):
        axes.annotate(
            f"tolerance {_sci(tol)}",
            xy=(where, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 17 + 11 * k),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=RED,
            arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.6, "shrinkA": 0, "shrinkB": 0},
        )
    regions = (
        ("exactly 0", [zero_x] if any(v is None for g in logs for p in g for v in p) else []),
        ("rounding-size", [v for v in positive if v < -12]),
        ("authored-size", [v for v in positive if v > -8]),
    )
    for text, found in regions:
        if found:
            center = (min(found) + max(found)) / 2
            axes.annotate(
                text,
                xy=(center, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=MUTED,
            )
    # The marker key sits in the right margin, level with the top of the axes, in absolute
    # inches so that it does not depend on the row pitch.
    for kind, offset in (("float64", 0.1), ("rational", 0.28)):
        y = 1 - offset / plot_h
        if kind == "float64":
            axes.scatter(
                [1.025],
                [y],
                s=20,
                marker="o",
                facecolor=BLUE,
                edgecolor=INK,
                linewidth=0.4,
                alpha=0.7,
                transform=axes.transAxes,
                clip_on=False,
            )
        else:
            axes.scatter(
                [1.025],
                [y],
                s=26,
                marker="D",
                facecolor="white",
                edgecolor=OCHRE,
                linewidth=1.0,
                transform=axes.transAxes,
                clip_on=False,
            )
        axes.text(1.05, y, kind, transform=axes.transAxes, fontsize=7.5, va="center", color=INK)
    bx = zero_x + 1.9
    mark = blended_transform_factory(axes.transData, axes.transAxes)
    for shift in (0.0, 0.45):
        axes.plot(
            [bx + shift - 0.2, bx + shift + 0.2],
            [-0.03, 0.03],
            color=INK,
            lw=0.8,
            transform=mark,
            clip_on=False,
        )
    return figure


def draw_column_sums(records: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Draw how far each column sum is from one, in float64 and in exact rationals.

    ``records`` is a list of dictionaries, one per ``(model, tensor, column)``, with the
    keys ``model`` (str), ``tensor`` (str), ``column`` (str, a label), ``float_deviation``
    (float, the absolute deviation of the left-folded float64 column sum from one, possibly
    ``0.0``), ``rational_deviation`` (a :class:`fractions.Fraction` or float, possibly
    ``0``, the same deviation computed exactly) and ``tolerance`` (a positive float, the
    tolerance the check applies).

    The x axis is ``log10`` of the deviation, so rounding error near 1e-16 and authored
    error near 1e-5 are both readable. A deviation of exactly zero has no logarithm and is
    not dropped: it is drawn in a shaded band at the left, marked ``0`` and broken off the
    scale. Rows are the ``(model, tensor)`` pairs in first-seen order, each with a float64
    dot (filled circle) and a rational dot (open diamond) per column. The tolerance is a
    dashed vertical line with its value written above it. The populations present are named
    above the axis: exactly 0, rounding-size (below 1e-12) and authored-size (above 1e-8).
    """
    return _save(build_column_sums(records), path)


# ----------------------------------------------------------------------------------------
# 3. Fibers


@_styled
def build_fibers(records: Sequence[Mapping[str, Any]]) -> Figure:
    """The figure of :func:`draw_fibers`, before it is written to disk."""
    rows = _records(records, ("law", "count"), "fiber")
    seen: set[str] = set()
    items: list[tuple[str, int]] = []
    for row in rows:
        law = str(row["law"])
        if law in seen:
            raise FigureError(f"the law {law!r} is listed twice")
        seen.add(law)
        items.append((law, _count(row["count"], "a fiber count")))
    items.sort(key=lambda item: (-item[1], item[0]))
    total = sum(count for _, count in items)
    columns = math.ceil(len(items) / 16)
    if columns > 3:
        raise FigureError("a fiber chart holds at most 48 laws")
    per = math.ceil(len(items) / columns)
    probe_fig, probe_canvas = _new_figure(FIG_WIDTH, 2)
    label_w = max(_measure(probe_fig, probe_canvas, law, 8)[0] for law, _ in items)
    top, bottom, outer = 0.5, 0.65, 0.1
    pitch = min(0.26, (_MAX_HEIGHT - top - bottom) / per)
    height = per * pitch + top + bottom
    figure, _ = _page(height)
    block = (FIG_WIDTH - 2 * outer) / columns
    plot_w = block - label_w - 0.55
    if plot_w < 0.8:
        raise FigureError("the law labels are too long for this many columns")
    peak = max((count for _, count in items), default=0) or 1
    x_max = peak * plot_w / (plot_w - 0.45)
    figure.text(
        outer / FIG_WIDTH,
        (height - 0.12) / height,
        f"{total} model{'' if total == 1 else 's'} in "
        f"{len(items)} fiber{'' if len(items) == 1 else 's'}",
        ha="left",
        va="top",
        fontsize=8.5,
        color=INK,
        fontweight="bold",
    )
    for c in range(columns):
        chunk = items[c * per : (c + 1) * per]
        axes = _axes_in(
            figure,
            height,
            outer + c * block + label_w + 0.2,
            bottom,
            plot_w,
            per * pitch,
        )
        _style_axes(axes)
        axes.set_xlim(0, x_max)
        axes.set_ylim(per - 0.5, -0.5)
        axes.set_yticks(range(len(chunk)))
        axes.set_yticklabels([law for law, _ in chunk])
        axes.tick_params(axis="y", length=0)
        axes.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        axes.grid(axis="x", color=GRAY, lw=0.5)
        axes.set_xlabel("models in the fiber", fontsize=8, color=INK)
        for r, (_, count) in enumerate(chunk):
            axes.hlines(r, 0, count, color=BLUE, lw=1.4, zorder=2)
            axes.plot(
                [count],
                [r],
                "o",
                ms=5.5,
                mfc=BLUE if count else "white",
                mec=BLUE,
                mew=1.2,
                zorder=3,
            )
            axes.annotate(
                str(count),
                (count, r),
                (7, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8,
                color=INK,
            )
        axes.annotate(
            "law",
            xy=(0, 1.0),
            xycoords=("axes fraction", "axes fraction"),
            xytext=(-6 - 0, 3),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8,
            color=MUTED,
        )
    return figure


def draw_fibers(records: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Draw the sizes of the fibers of an enumerated evaluation map.

    ``records`` is a list of dictionaries with ``law`` (str, a short label such as
    ``"(1/2, 1/2)"``, unique) and ``count`` (int, the number of enumerated models whose
    evaluation reduct is that law). Laws are ordered by descending count and then by label,
    so two calls with the same data give the same figure. Each fiber is a lollipop with its
    count written at the end of the stem; an empty fiber is an open circle. The total number
    of models and the number of fibers are written at the top left. Beyond 16 laws the chart
    continues in a second and third column, and beyond 48 it is refused.
    """
    return _save(build_fibers(records), path)


# ----------------------------------------------------------------------------------------
# 4. Theory diagram


def _exit_distance(
    start: tuple[float, float], direction: tuple[float, float], hw: float, hh: float
) -> float:
    """The distance along ``direction`` from ``start`` (relative to a box center) to the edge."""
    best = math.inf
    for s, d, half in ((start[0], direction[0], hw), (start[1], direction[1], hh)):
        if abs(d) > 1e-12:
            t = ((half if d > 0 else -half) - s) / d
            if t >= 0:
                best = min(best, t)
    return best


def _crosses(
    start: tuple[float, float], end: tuple[float, float], box: tuple[float, float, float, float]
) -> bool:
    """Whether the segment from ``start`` to ``end`` passes through the open box ``box``.

    ``box`` is ``(x0, y0, x1, y1)``. The test clips the segment against each pair of box
    sides in turn and asks whether a stretch of positive length is left inside.
    """
    t0, t1 = 0.0, 1.0
    for a, b, low, high in ((start[0], end[0], box[0], box[2]), (start[1], end[1], box[1], box[3])):
        step = b - a
        if abs(step) < 1e-12:
            if not low < a < high:
                return False
            continue
        near, far = sorted(((low - a) / step, (high - a) / step))
        t0, t1 = max(t0, near), min(t1, far)
        if t0 >= t1:
            return False
    return True


@_styled
def build_theory_diagram(
    nodes: Sequence[Mapping[str, Any]], arrows: Sequence[Mapping[str, Any]]
) -> Figure:
    """The figure of :func:`draw_theory_diagram`, before it is written to disk."""
    node_rows = _records(nodes, ("id", "label", "row", "col"), "diagram node")
    by_id: dict[str, Mapping[str, Any]] = {}
    cells: set[tuple[int, int]] = set()
    for node in node_rows:
        key = str(node["id"])
        cell = (_count(node["row"], "a node row"), _count(node["col"], "a node col"))
        if key in by_id:
            raise FigureError(f"the node id {key!r} is used twice")
        if cell in cells:
            raise FigureError(f"two nodes share the cell {cell}")
        by_id[key] = node
        cells.add(cell)
    arrow_rows = (
        []
        if not arrows
        else _records(arrows, ("source", "target", "label", "style"), "diagram arrow")
    )
    for arrow in arrow_rows:
        if str(arrow["source"]) not in by_id or str(arrow["target"]) not in by_id:
            raise FigureError("an arrow joins a node that is not listed")
        if arrow["style"] not in ARROW_STYLES:
            raise FigureError(f"an arrow style is one of {', '.join(ARROW_STYLES)}")
        if arrow["source"] == arrow["target"]:
            raise FigureError("an arrow cannot join a node to itself")
    n_rows = 1 + max(r for r, _ in cells)
    n_cols = 1 + max(c for _, c in cells)
    probe_fig, probe_canvas = _new_figure(FIG_WIDTH, 2)
    size: dict[str, tuple[float, float]] = {}
    for key, node in by_id.items():
        lw, lh = _measure(probe_fig, probe_canvas, str(node["label"]), 11)
        caption = node.get("caption")
        cw, ch = _measure(probe_fig, probe_canvas, str(caption), 8) if caption else (0.0, 0.0)
        size[key] = (max(lw, cw) + 0.3, lh + (ch + 0.06 if caption else 0.0) + 0.22)
    tallest = max(h for _, h in size.values())
    size = {key: (w, tallest) for key, (w, _) in size.items()}
    margin = 0.15
    row_pitch = min(1.3, (_MAX_HEIGHT - 2 * margin) / n_rows)
    if row_pitch < 0.8:
        raise FigureError("too many rows for one theory diagram")
    col_pitch = min(2.7, (FIG_WIDTH - 2 * margin) / n_cols)
    height = n_rows * row_pitch + 2 * margin
    figure, _ = _page(height)
    axes = _canvas_axes(figure, margin=0.0)
    axes.set_xlim(0, FIG_WIDTH)
    axes.set_ylim(0, height)
    x0 = (FIG_WIDTH - n_cols * col_pitch) / 2
    center: dict[str, tuple[float, float]] = {}
    for key, node in by_id.items():
        cx = x0 + (int(node["col"]) + 0.5) * col_pitch
        cy = height - margin - (int(node["row"]) + 0.5) * row_pitch
        center[key] = (cx, cy)
        w, h = size[key]
        axes.add_patch(
            FancyBboxPatch(
                (cx - w / 2, cy - h / 2),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.07",
                fc=BLUE_TINT,
                ec=BLUE,
                lw=1.0,
                zorder=3,
            )
        )
        caption = node.get("caption")
        if caption:
            _, ch = _measure(probe_fig, probe_canvas, str(caption), 8)
            _, lh = _measure(probe_fig, probe_canvas, str(node["label"]), 11)
            axes.text(
                cx,
                cy + (lh + ch + 0.06) / 2 - lh / 2,
                str(node["label"]),
                ha="center",
                va="center",
                fontsize=11,
                color=INK,
                zorder=4,
            )
            axes.text(
                cx,
                cy - (lh + ch + 0.06) / 2 + ch / 2,
                str(caption),
                ha="center",
                va="center",
                fontsize=8,
                color=MUTED,
                zorder=4,
            )
        else:
            axes.text(
                cx,
                cy,
                str(node["label"]),
                ha="center",
                va="center",
                fontsize=11,
                color=INK,
                zorder=4,
            )
    for arrow in arrow_rows:
        for key, (cx, cy) in center.items():
            if key in (str(arrow["source"]), str(arrow["target"])):
                continue
            w, h = size[key]
            box = (cx - w / 2 - 0.03, cy - h / 2 - 0.03, cx + w / 2 + 0.03, cy + h / 2 + 0.03)
            if _crosses(center[str(arrow["source"])], center[str(arrow["target"])], box):
                raise FigureError(
                    f"the arrow {arrow['source']!r} to {arrow['target']!r} passes through "
                    f"the node {key!r}; move a node on the grid"
                )
    pairs: defaultdict[frozenset[str], list[int]] = defaultdict(list)
    for index, arrow in enumerate(arrow_rows):
        pairs[frozenset((str(arrow["source"]), str(arrow["target"])))].append(index)
    gap, hook = 0.05, 0.055
    for members in pairs.values():
        for k, index in enumerate(members):
            arrow = arrow_rows[index]
            source, target = str(arrow["source"]), str(arrow["target"])
            first, second = sorted((source, target))
            (ax_, ay_), (bx_, by_) = center[first], center[second]
            span = math.hypot(bx_ - ax_, by_ - ay_)
            canon = (-(by_ - ay_) / span, (bx_ - ax_) / span)
            if canon[1] < -1e-9 or (abs(canon[1]) <= 1e-9 and canon[0] < 0):
                canon = (-canon[0], -canon[1])
            offset = (k - (len(members) - 1) / 2) * 0.24
            shift = (canon[0] * offset, canon[1] * offset)
            (sx, sy), (tx, ty) = center[source], center[target]
            length = math.hypot(tx - sx, ty - sy)
            u = ((tx - sx) / length, (ty - sy) / length)
            d0 = _exit_distance(shift, u, size[source][0] / 2, size[source][1] / 2)
            d1 = _exit_distance(shift, (-u[0], -u[1]), size[target][0] / 2, size[target][1] / 2)
            style = str(arrow["style"])
            tail = d0 + gap + (hook + 0.02 if style == "inclusion" else 0.0)
            start = (sx + shift[0] + u[0] * tail, sy + shift[1] + u[1] * tail)
            end = (tx + shift[0] - u[0] * (d1 + gap), ty + shift[1] - u[1] * (d1 + gap))
            color = BLUE if style == "reduct" else INK
            axes.add_patch(
                FancyArrowPatch(
                    start,
                    end,
                    arrowstyle="->" if style == "inclusion" else "-|>",
                    mutation_scale=10,
                    color=color,
                    lw=1.1,
                    ls=(0, (4, 2.5)) if style == "reduct" else "-",
                    shrinkA=0,
                    shrinkB=0,
                    zorder=2,
                )
            )
            if style == "inclusion":
                arc = CurvePath.arc(90, 270)
                turn = Affine2D().scale(hook).translate(0, hook).rotate(math.atan2(u[1], u[0]))
                turn = turn.translate(*start)
                axes.add_patch(
                    PathPatch(arc.transformed(turn), fc="none", ec=color, lw=1.1, zorder=2)
                )
            lw_, lh_ = _measure(probe_fig, probe_canvas, str(arrow["label"]), 8.5)
            side = 1.0 if (len(members) == 1 or offset >= 0) else -1.0
            if len(members) > 1 and offset == 0:
                side = 1.0
            clear = abs(canon[0]) * lw_ / 2 + abs(canon[1]) * lh_ / 2 + 0.05
            mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            axes.text(
                mid[0] + canon[0] * side * clear,
                mid[1] + canon[1] * side * clear,
                str(arrow["label"]),
                ha="center",
                va="center",
                fontsize=8.5,
                color=color,
                zorder=5,
            )
    return figure


def draw_theory_diagram(
    nodes: Sequence[Mapping[str, Any]], arrows: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    """Draw a commutative-diagram style picture of theories and interpretations.

    ``nodes`` is a list of dictionaries with ``id`` (str, unique), ``label`` (str, may hold
    simple mathtext such as ``r"$\\mathbb{T}_{\\mathrm{stoch}}$"``), ``row`` and ``col``
    (non-negative ints, the grid cell, row zero on top) and an optional ``caption`` (str,
    a second line such as ``"27 models"``). ``arrows`` is a list of dictionaries with
    ``source`` and ``target`` (node ids), ``label`` (str) and ``style``, one of
    ``"inclusion"`` (a hook arrow, for a theory that extends another), ``"interpretation"``
    (a plain arrow) and ``"reduct"`` (a dashed arrow, for the reduct of a model along
    an interpretation). Arrows are straight and are cut at the node boxes. Two arrows
    between the same pair of nodes run side by side with their labels on opposite sides,
    and a single arrow carries its label above, or to the right of a vertical arrow. A
    node that lies on the straight line between the ends of an arrow is refused with
    :class:`~categorical_gnn.figures.FigureError`, so the caller arranges the grid to keep
    arrows clear of other nodes. The function draws what it is given and does not check
    commutativity.
    """
    return _save(build_theory_diagram(nodes, arrows), path)


# ----------------------------------------------------------------------------------------
# 5. Sequent families


def _family_order(families: Sequence[str]) -> list[str]:
    known = [f for f in FAMILY_ORDER if f in families]
    return [*known, *sorted(f for f in set(families) if f not in FAMILY_ORDER)]


@_styled
def build_sequent_families(records: Sequence[Mapping[str, Any]]) -> Figure:
    """The figure of :func:`draw_sequent_families`, before it is written to disk."""
    rows = _records(records, ("model", "theory", "family", "count"), "sequent-family")
    bars: dict[tuple[str, str], dict[str, int]] = {}
    for row in rows:
        bar = bars.setdefault((str(row["model"]), str(row["theory"])), {})
        family = str(row["family"])
        bar[family] = bar.get(family, 0) + _count(row["count"], "a sequent count")
    # A model's bars sit together, in first-seen order, even if its records are not adjacent.
    models_seen = list(dict.fromkeys(model for model, _ in bars))
    bars = {key: bars[key] for model in models_seen for key in bars if key[0] == model}
    families = _family_order([str(row["family"]) for row in rows])
    if len(families) > len(_HATCHES):
        raise FigureError(
            f"a sequent-family figure holds at most {len(_HATCHES)} families, "
            "so that each has its own hatching"
        )
    style = {f: (_STRONG[i % 4], _TINT[i % 4], _HATCHES[i]) for i, f in enumerate(families)}
    probe_fig, probe_canvas = _new_figure(FIG_WIDTH, 2)
    model_w = max(_measure(probe_fig, probe_canvas, m, 8, fontweight="bold")[0] for m, _ in bars)
    theory_w = max(_measure(probe_fig, probe_canvas, t, 8)[0] for _, t in bars)
    left = model_w + theory_w + 0.45
    right = 0.2
    plot_w = FIG_WIDTH - left - right
    if plot_w < 1.5:
        raise FigureError("the model and theory labels are too long for this figure")
    key_rows: list[list[tuple[str, float]]] = [[]]
    used = 0.0
    for family in families:
        width = _measure(probe_fig, probe_canvas, family, 7.5)[0] + 0.42
        if used + width > FIG_WIDTH - 0.2 and key_rows[-1]:
            key_rows.append([])
            used = 0.0
        key_rows[-1].append((family, width))
        used += width
    models: list[str] = []
    for model, _ in bars:
        if model not in models:
            models.append(model)
    gaps = len(models) - 1
    top, bottom = 0.15 + 0.2 * len(key_rows) + 0.1, 0.7
    pitch = min(0.3, (_MAX_HEIGHT - top - bottom - gaps * 0.18) / len(bars))
    if pitch < 0.19:
        raise FigureError("too many bars for one sequent-family figure")
    plot_h = len(bars) * pitch + gaps * 0.18
    height = plot_h + top + bottom
    figure, _ = _page(height)
    axes = _axes_in(figure, height, left, bottom, plot_w, plot_h)
    _style_axes(axes)
    total_max = max(sum(bar.values()) for bar in bars.values()) or 1
    x_max = total_max * plot_w / (plot_w - 0.4)
    axes.set_xlim(0, x_max)
    # row positions in inches from the top, with a gap between model groups
    ypos: list[float] = []
    y = 0.0
    previous = None
    for model, _ in bars:
        if previous is not None and model != previous:
            y += 0.18
        ypos.append(y + pitch / 2)
        y += pitch
        previous = model
    axes.set_ylim(plot_h, 0)
    axes.set_yticks(ypos)
    axes.set_yticklabels([theory for _, theory in bars])
    axes.tick_params(axis="y", length=0)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axes.grid(axis="x", color=GRAY, lw=0.5)
    axes.set_xlabel("sequents", fontsize=8, color=INK)
    first_row: dict[str, float] = {}
    for (model, _), position in zip(bars, ypos, strict=True):
        first_row.setdefault(model, position)
    for model, position in first_row.items():
        axes.annotate(
            model,
            xy=(0.0, position),
            xycoords=("axes fraction", "data"),
            xytext=(-(theory_w * 72 + 12), 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=INK,
        )
    for (model_name, theory), position in zip(bars, ypos, strict=True):
        bar = bars[model_name, theory]
        start = 0
        for family in families:
            count = bar.get(family, 0)
            if not count:
                continue
            strong, tint, hatch = style[family]
            axes.barh(
                position,
                count,
                left=start,
                height=pitch * 0.72,
                color=tint,
                edgecolor=strong,
                hatch=hatch,
                linewidth=0.6,
                zorder=2,
            )
            seg_in = count / x_max * plot_w
            digits = _measure(probe_fig, probe_canvas, str(count), 7)[0]
            if seg_in >= digits + 0.1:
                axes.text(
                    start + count / 2,
                    position,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=INK,
                    zorder=4,
                    bbox={
                        "boxstyle": "square,pad=0.12",
                        "fc": "white",
                        "ec": "none",
                        "alpha": 0.85,
                    },
                )
            start += count
        axes.annotate(
            str(start),
            (start, position),
            (4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=INK,
        )
    # key: one row of swatches per wrapped line, placed above the bars
    for r, entries in enumerate(key_rows):
        x = 0.1
        y_key = height - 0.15 - 0.2 * r - 0.1
        for family, width in entries:
            strong, tint, hatch = style[family]
            figure.add_artist(
                Rectangle(
                    (x / FIG_WIDTH, (y_key - 0.065) / height),
                    0.2 / FIG_WIDTH,
                    0.13 / height,
                    transform=figure.transFigure,
                    facecolor=tint,
                    edgecolor=strong,
                    hatch=hatch,
                    linewidth=0.6,
                )
            )
            figure.text(
                (x + 0.27) / FIG_WIDTH,
                y_key / height,
                family,
                ha="left",
                va="center",
                fontsize=7.5,
                color=INK,
            )
            x += width
    return figure


def draw_sequent_families(records: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Draw sequent counts by family as stacked horizontal bars.

    ``records`` is a list of dictionaries with ``model`` (str), ``theory`` (str, such as
    ``"Stoch"``), ``family`` (str, the sequent name prefix such as ``"closure"``) and
    ``count`` (int). Records with the same model, theory and family are added. One bar is
    drawn for each ``(model, theory)`` pair in first-seen order, and the bars of one model
    sit together under the model name. Families are stacked in the order of
    :data:`FAMILY_ORDER`, then any other family by name, so a family has the same position
    in every bar. Each family has its own hatching as well as its own color, which allows at
    most eight families. Bars of one model are grouped even when its records are not
    adjacent. Segments wide enough carry their count, the total is written at the end of
    each bar, and a row of swatches above the bars names the families.
    """
    return _save(build_sequent_families(records), path)


# ----------------------------------------------------------------------------------------
# 6. Crosswalk


def _blend(fraction: float) -> str:
    """A hex color between white and the main line ink."""
    base = bytes.fromhex(BLUE.removeprefix("#"))
    parts = [round(255 + (c - 255) * fraction) for c in base]
    return "#{:02x}{:02x}{:02x}".format(*parts)


def _ordered(seen: Sequence[str], canon: Sequence[str]) -> list[str]:
    return [*(c for c in canon if c in seen), *(s for s in dict.fromkeys(seen) if s not in canon)]


@_styled
def build_crosswalk(records: Sequence[Mapping[str, Any]]) -> Figure:
    """The figure of :func:`draw_crosswalk`, before it is written to disk."""
    rows = _records(records, ("relation", "kind", "count"), "crosswalk")
    cells: dict[tuple[str, str], int] = {}
    relations: list[str] = []
    kinds: list[str] = []
    for row in rows:
        relation = "no Lean counterpart" if row["relation"] is None else str(row["relation"])
        kind = "none" if row["kind"] is None else str(row["kind"])
        relations.append(relation)
        kinds.append(kind)
        cells[relation, kind] = cells.get((relation, kind), 0) + _count(
            row["count"], "a crosswalk count"
        )
    relations = _ordered(relations, RELATION_ORDER)
    kinds = _ordered(kinds, KIND_ORDER)
    probe_fig, probe_canvas = _new_figure(FIG_WIDTH, 2)
    label_w = max(_measure(probe_fig, probe_canvas, r, 9)[0] for r in [*relations, "all"])
    left = label_w + 0.25
    cell_w = min(0.95, (FIG_WIDTH - left - 0.1) / (len(kinds) + 1))
    head = 0.45
    cell_h = min(0.5, (_MAX_HEIGHT - head - 0.1) / (len(relations) + 1))
    if cell_h < 0.22:
        raise FigureError("too many relations for one crosswalk figure")
    height = head + 0.1 + cell_h * (len(relations) + 1)
    figure, _ = _page(height)
    axes = _canvas_axes(figure, margin=0.0)
    axes.set_xlim(0, FIG_WIDTH)
    axes.set_ylim(0, height)
    peak = max(cells.values(), default=0) or 1
    row_total = {r: sum(cells.get((r, k), 0) for k in kinds) for r in relations}
    col_total = {k: sum(cells.get((r, k), 0) for r in relations) for k in kinds}
    grand = sum(row_total.values())
    for j, kind in enumerate([*kinds, "all"]):
        axes.text(
            left + (j + 0.5) * cell_w,
            height - head + 0.1,
            kind,
            ha="center",
            va="bottom",
            fontsize=9,
            color=MUTED if kind == "all" else INK,
        )
    for i, relation in enumerate([*relations, "all"]):
        top = height - head - 0.1 - i * cell_h
        axes.text(
            left - 0.12,
            top - cell_h / 2,
            relation,
            ha="right",
            va="center",
            fontsize=9,
            color=MUTED if relation == "all" else INK,
        )
        for j, kind in enumerate([*kinds, "all"]):
            total_cell = relation == "all" or kind == "all"
            if relation == "all" and kind == "all":
                count = grand
            elif relation == "all":
                count = col_total[kind]
            elif kind == "all":
                count = row_total[relation]
            else:
                count = cells.get((relation, kind), 0)
            share = 0.0 if total_cell else math.sqrt(count / peak)
            axes.add_patch(
                Rectangle(
                    (left + j * cell_w + 0.03, top - cell_h + 0.03),
                    cell_w - 0.06,
                    cell_h - 0.06,
                    fc="white" if total_cell else _blend(0.08 + 0.92 * share),
                    ec=GRAY if total_cell or count == 0 else BLUE,
                    lw=0.8,
                )
            )
            axes.text(
                left + (j + 0.5) * cell_w,
                top - cell_h / 2,
                str(count),
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold" if total_cell else "normal",
                color=MUTED if total_cell or count == 0 else ("white" if share > 0.55 else INK),
            )
    return figure


def draw_crosswalk(records: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Draw the crosswalk as a matrix of relation by kind with counts in the cells.

    ``records`` is a list of dictionaries with ``relation`` (str or ``None``: mirrors,
    instance-checks, corresponds; ``None`` is shown as "no Lean counterpart"), ``kind`` (str
    or ``None``: structure, def, theorem, instance; ``None`` is shown as "none") and
    ``count`` (int). Counts for the same pair are added. Rows follow :data:`RELATION_ORDER`
    and columns follow :data:`KIND_ORDER`, with any other value after them in first-seen
    order. Every cell prints its count, so shading is a second cue and never the only one.
    A margin row and column give the totals.
    """
    return _save(build_crosswalk(records), path)


# ----------------------------------------------------------------------------------------
# 7. Tying


@_styled
def build_tying(records: Sequence[Mapping[str, Any]]) -> Figure:
    """The figure of :func:`draw_tying`, before it is written to disk."""
    rows = _records(records, ("hypothesis", "dimension"), "tying")
    items = [
        (
            str(r["hypothesis"]),
            _count(r["dimension"], "a dimension"),
            None if r.get("models") is None else _count(r["models"], "a model count"),
        )
        for r in rows
    ]
    probe_fig, probe_canvas = _new_figure(FIG_WIDTH, 2)
    label_w = max(_measure(probe_fig, probe_canvas, name, 8.5)[0] for name, _, _ in items)
    annotations = [
        f"{dim}" if models is None else f"{dim}  ({models} model{'' if models == 1 else 's'})"
        for _, dim, models in items
    ]
    note_w = max(_measure(probe_fig, probe_canvas, a, 8.5)[0] for a in annotations)
    left, right, top, bottom = label_w + 0.25, 0.15, 0.5, 0.7
    plot_w = FIG_WIDTH - left - right
    if plot_w < 1.5:
        raise FigureError("the hypothesis labels are too long for this figure")
    if plot_w - note_w - 0.15 < 0.5:
        raise FigureError("the dimension notes are too wide for this figure")
    pitch = min(0.36, (_MAX_HEIGHT - top - bottom) / len(items))
    if pitch < 0.19:
        raise FigureError("too many hypotheses for one tying figure")
    height = len(items) * pitch + top + bottom
    figure, _ = _page(height)
    axes = _axes_in(figure, height, left, bottom, plot_w, len(items) * pitch)
    _style_axes(axes)
    peak = max(dim for _, dim, _ in items) or 1
    x_max = peak * plot_w / (plot_w - note_w - 0.15)
    axes.set_xlim(0, x_max)
    axes.set_ylim(len(items) - 0.5, -0.5)
    axes.set_yticks(range(len(items)))
    axes.set_yticklabels([name for name, _, _ in items], fontsize=8.5)
    axes.tick_params(axis="y", length=0)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes.grid(axis="x", color=GRAY, lw=0.5)
    axes.set_xlabel("dimension (parameter count)", fontsize=8.5, color=INK)
    baseline = items[0][1]
    axes.axvline(baseline, color=MUTED, lw=0.9, ls=(0, (4, 2.5)), zorder=1)
    axes.annotate(
        "before",
        xy=(baseline, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    for r, ((_, dim, _), note) in enumerate(zip(items, annotations, strict=True)):
        first = r == 0
        axes.barh(
            r,
            dim,
            height=0.62,
            color=GRAY if first else BLUE_TINT,
            edgecolor=MUTED if first else BLUE,
            hatch="///" if first else "",
            linewidth=0.8,
            zorder=2,
        )
        axes.annotate(
            note,
            (dim, r),
            (5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    return figure


def draw_tying(records: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Draw the parameter count of an architecture before and after structural hypotheses.

    ``records`` is a list of dictionaries in the order the hypotheses are applied, with
    ``hypothesis`` (str, a short label), ``dimension`` (int, the parameter count of the
    architecture under that hypothesis) and optionally ``models`` (int, the number of
    models that remain). The first record is the reference, the architecture before any
    hypothesis, drawn as a hatched gray bar with a dashed line down from it labeled
    "before". Each later record is a shaded bar. The dimension is written at the end of each
    bar, with the model count when there is one. The axis starts at zero.
    """
    return _save(build_tying(records), path)


# ----------------------------------------------------------------------------------------
# 8. String diagram gallery


@_styled
def build_string_diagram_gallery(diagrams: Sequence[tuple[str, Any]]) -> Figure:
    """The figure of :func:`draw_string_diagram_gallery`, before it is written to disk."""
    items = list(diagrams)
    if not items:
        raise FigureError("a diagram gallery needs at least one diagram")
    if len(items) > 12:
        raise FigureError("a diagram gallery holds at most 12 diagrams")
    metrics: list[_DiagramMetrics] = []
    for entry in items:
        if not isinstance(entry, tuple) or len(entry) != 2 or not isinstance(entry[0], str):
            raise FigureError("each gallery entry is a (name, diagram) pair")
        try:
            metrics.append(_DiagramMetrics(entry[1]))
        except AttributeError as error:
            raise FigureError("a gallery entry holds something that is not a diagram") from error
    probe_fig, probe_canvas = _new_figure(FIG_WIDTH, 2)
    captions = [f"{_letter(i)} {name}" for i, (name, _) in enumerate(items)]
    caption_w = [_measure(probe_fig, probe_canvas, c, 8.5, fontweight="bold")[0] for c in captions]
    head_room = 0.5
    foot, gap = 0.38, 0.12
    count = len(items)

    def units(chunk: range) -> float:
        """Vertical layout units that a row of diagrams needs, for its deepest diagram."""
        return max(len(metrics[i].inside) for i in chunk) * 1.1 + 2 * 0.45 + 0.3 + head_room

    def fit(chunk: range, ceiling: float) -> float | None:
        """The largest scale at most ``ceiling`` at which the chunk fits across the page."""
        scale = ceiling
        while scale >= 0.2:
            slots = [max(metrics[i].x_span * scale, caption_w[i] + 0.1) for i in chunk]
            if sum(slots) + gap * (len(chunk) + 1) <= FIG_WIDTH:
                return scale
            scale *= 0.95
        return None

    best: tuple[float, list[range]] | None = None
    for n_rows in range(1, min(count, 3) + 1):
        per_row = math.ceil(count / n_rows)
        chunks = [range(k, min(k + per_row, count)) for k in range(0, count, per_row)]
        ceiling = min(0.95, (_MAX_HEIGHT - foot * len(chunks)) / sum(units(c) for c in chunks))
        fitted = [fit(chunk, ceiling) for chunk in chunks]
        if ceiling > 0 and all(f is not None for f in fitted):
            scale = min(f for f in fitted if f is not None)
            if best is None or scale > best[0] * 1.15:
                best = (scale, chunks)
    if best is None:
        raise FigureError("too many diagrams for one figure")
    scale, chunks = best
    height = sum(units(chunk) * scale + foot for chunk in chunks)
    figure, _ = _page(height)
    top = height
    for chunk in chunks:
        rows_here = max(len(metrics[i].inside) for i in chunk)
        band = units(chunk) * scale
        slots = [max(metrics[i].x_span * scale, caption_w[i] + 0.1) for i in chunk]
        spare = (FIG_WIDTH - sum(slots)) / (len(chunk) + 1)
        x = spare
        base = top - band - foot
        for i, slot in zip(chunk, slots, strict=True):
            axes = _axes_in(figure, height, x, base + foot, slot, band)
            axes.set_axis_off()
            _paint_string_diagram(
                axes,
                metrics[i],
                half=slot / (2 * scale),
                layer_room=rows_here,
                head_room=head_room,
                name_size=7.5,
                box_size=9.0,
            )
            figure.text(
                (x + slot / 2) / FIG_WIDTH,
                (base + 0.1) / height,
                captions[i],
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=INK,
            )
            x += slot + spare
        top = base
    return figure


def draw_string_diagram_gallery(diagrams: Sequence[tuple[str, Any]], path: Path) -> Path:
    """Draw several DisCoPy Markov diagrams side by side.

    ``diagrams`` is a sequence of ``(name, diagram)`` pairs, where each diagram is a
    ``discopy.markov`` diagram of the kind :func:`categorical_gnn.figures.draw_string_diagram`
    accepts. The drawing logic is that function's: time runs downward, a copy is a dot, a
    discard is a bar, a swap is a crossing. All diagrams share one scale and start at the
    same height, and each is captioned ``(a) name``, ``(b) name`` and so on. The diagrams go in
    one row when they fit at a legible scale and otherwise in two or three rows of equal
    count. At most 12 diagrams are accepted.
    """
    return _save(build_string_diagram_gallery(diagrams), path)
