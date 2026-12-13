"""Opening figures for the manuscript, drawn from the build's finite instance checks."""

from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

from matplotlib import style
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.patches import Circle, Rectangle, Wedge

from .figures import _save

INK = "#121212"
TEAL = "#2c2c2c"
MINT = "#a0a0a0"
GOLD = "#ffffff"
RED = "#636363"
PAPER = "#fafafa"
RULE = "#c7c7c7"


class _Plate:
    """Draw in a fixed coordinate system so the template can scale each whole plate."""

    def __init__(self, *, dark: bool = False) -> None:
        self.figure = Figure(figsize=(7, 5.5 if dark else 7.2), facecolor=INK if dark else PAPER)
        self.ax = self.figure.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, 700), ylim=(550 if dark else 720, 0))
        self.ax.set_axis_off()

    def label(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 11,
        color: str = INK,
        *,
        bold: bool = False,
        center: bool = False,
    ) -> None:
        self.ax.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            family="DejaVu Sans",
            va="center",
            ha="center" if center else "left",
            weight="bold" if bold else "normal",
            linespacing=1.45,
        )

    def rule(self, y: int) -> None:
        self.ax.plot([35, 665], [y, y], color=RULE, linewidth=0.8)

    def frame(self, section: str, title: str, note: str) -> None:
        self.label(35, 36, section.upper(), 10, TEAL, bold=True)
        self.label(35, 88, title, 18, bold=True)
        self.rule(124)
        self.rule(620)
        self.label(35, 666, note, 11)


def _cover(stages: Sequence[dict[str, Any]]) -> _Plate:
    plate = _Plate(dark=True)
    plate.label(35, 45, "A FINITE CHANNEL   /   PROBABILITY MASS", 10, MINT, bold=True)
    plate.label(35, 102, "From a latent state to a reading", 19, "white", bold=True)
    for i, (stage, name) in enumerate(zip(stages, ("Prior", "Sensor", "Readout"), strict=True)):
        x = 126 + 224 * i
        for r in (88, 98):
            plate.ax.add_patch(Circle((x, 275), r, fill=False, edgecolor="#4e4e4e", lw=0.8))
        for start, end, color in (
            (0, float(Fraction(stage["mass"][0])), MINT),
            (float(Fraction(stage["mass"][0])), 1, GOLD),
        ):
            plate.ax.add_patch(
                Wedge(
                    (x, 275),
                    81,
                    360 * start - 90,
                    360 * end - 90,
                    width=23,
                    facecolor=color,
                    edgecolor=INK,
                    linewidth=2,
                )
            )
        plate.label(x, 275, stage["mass"][0], 14, "white", center=True, bold=True)
        plate.label(x, 410, name, 14, "white", center=True, bold=True)
    for x in (238, 462):
        plate.label(x, 275, "→", 18, "white", center=True)
    plate.label(35, 493, "First label  /  fraction shown", 11, MINT, bold=True)
    plate.label(410, 493, "Second label  /  remainder", 11, GOLD, bold=True)
    return plate


def _coin(coin: Mapping[str, str]) -> _Plate:
    plate = _Plate()
    plate.frame(
        "Finite models   /   grid with halves",
        "Which assignments survive?",
        "The laws apply independently to both likelihood columns and the prior.\n"
        "Fixing the authored entries then selects one stochastic assignment.",
    )
    plate.label(35, 169, coin["COIN_ASSIGNMENTS"], 24, TEAL, bold=True)
    plate.label(190, 169, "assignments before the probability laws", 12)
    plate.label(35, 225, "Each entry takes zero, one half, one or overflow.", 11)
    for i, (a, b) in enumerate((("0", "1"), ("½", "½"), ("1", "0"))):
        x = 136 + 214 * i
        for j, (value, h, color) in enumerate(((a, i * 70, TEAL), (b, (2 - i) * 70, RED))):
            bx = x - 45 + j * 52
            plate.ax.add_patch(Rectangle((bx, 278), 38, 140, facecolor="#e1e1e1"))
            plate.ax.add_patch(Rectangle((bx, 418 - h), 38, h, facecolor=color))
            plate.label(bx + 19, 449, value, 14, color, bold=True, center=True)
    plate.label(350, 494, "Every allowed pair is nonnegative and sums to one.", 11, center=True)
    plate.label(35, 560, coin["COIN_STOCHASTIC_MODELS"], 24, TEAL, bold=True)
    plate.label(120, 560, "stochastic assignments  ·  one pair per column", 12)
    return plate


def _laws(rows: Sequence[dict[str, Any]]) -> _Plate:
    plate = _Plate()
    plate.frame(
        "Authored tensors   /   instance checks",
        "Arithmetic changes the verdict",
        "A filled circle means every stochastic law passed. A dash marks a failure.\n"
        "The rows keep the original axes and numeric entries.",
    )
    names = list(dict.fromkeys(row["model"] for row in rows))
    cells = {(row["model"], row["column"]): row["passed"] for row in rows}
    cols = ("float, exact", "float, tolerance", "rationals")
    for j, (col, title) in enumerate(
        zip(cols, ("Exact float", "Tolerance", "Rational"), strict=True)
    ):
        x = 378 + 114 * j
        plate.label(x, 155, title, 10, TEAL, bold=True, center=True)
        plate.label(
            x,
            584,
            f"{sum(cells[name, col] for name in names)} / {len(names)}",
            12,
            TEAL,
            bold=True,
            center=True,
        )
    for i, name in enumerate(names):
        y = 188 + 365 * i / (len(names) - 1)
        plate.label(35, y, name.replace("_", " "), 10)
        for j, col in enumerate(cols):
            x = 378 + 114 * j
            if cells[name, col]:
                plate.ax.add_patch(Circle((x, y), 7, facecolor=TEAL))
            else:
                plate.ax.plot([x - 6, x + 6], [y, y], linewidth=2, color=RED)
    plate.label(35, 584, "Passing models", 11, TEAL, bold=True)
    return plate


def _fisher(stages: Sequence[dict[str, Any]], loss: str) -> _Plate:
    plate = _Plate()
    plate.frame(
        "Fixed likelihoods   /   local sensitivity",
        "How much information survives?",
        "Bar length shows information relative to the prior. Each loss is a\n"
        "weighted mean squared score difference on positive support.",
    )
    plate.label(35, 166, "Direction at the prior", 11, TEAL, bold=True)
    plate.label(407, 166, "(" + ", ".join(stages[0]["direction"]) + ")", 14, bold=True)
    prior = Fraction(stages[0]["information"])
    for i, (row, name) in enumerate(zip(stages, ("Prior", "Sensor", "Readout"), strict=True)):
        y = 225 + 100 * i
        plate.label(35, y, name, 13, bold=True)
        plate.label(210, y, "First slope   " + row["direction"][0], 11)
        plate.label(490, y, row["information"], 13, TEAL, bold=True)
        plate.ax.add_patch(Rectangle((35, y + 24), 630, 25, facecolor=RULE))
        width = 630 * float(Fraction(row["information"]) / prior)
        plate.ax.add_patch(Rectangle((35, y + 24), width, 25, facecolor=TEAL))
    plate.label(35, 545, "Total loss", 13, RED, bold=True)
    plate.label(210, 545, "Prior minus readout", 11)
    plate.label(490, 545, loss, 13, RED, bold=True)
    return plate


def _bridge(rows: Sequence[dict[str, Any]]) -> _Plate:
    plate = _Plate()
    plate.frame(
        "Crosswalk   /   scopes of evidence",
        "What does a Lean link establish?",
        "Each dot represents a crosswalk entry. A link identifies a declaration.\n"
        "An instance check has a narrower scope than the linked theorem.",
    )
    counts: Counter[str | None] = Counter()
    for row in rows:
        counts[row["relation"]] += row["count"]
    styles = (
        ("mirrors", "Mirrors a definition", TEAL),
        ("instance-checks", "Checks finite instances", INK),
        ("corresponds", "Shares a subject", RED),
        (None, "No Lean counterpart", "#4c4c4c"),
    )
    for i, (key, title, color) in enumerate(styles):
        y = 188 + 110 * i
        plate.label(35, y, str(counts[key]), 21, color, bold=True)
        plate.label(108, y, title, 12, bold=True)
        for j in range(counts[key]):
            plate.ax.add_patch(
                Circle((365 + 16 * (j % 19), y - 15 + 16 * (j // 19)), 5.5, facecolor=color)
            )
        if i < 3:
            plate.rule(y + 54)
    return plate


def rgb_digest(path: Path) -> str:
    """Fingerprint decoded RGB pixels to check placement despite PDF recompression."""
    pixels = (imread(path)[:, :, :3] * 255).round().astype("uint8")
    return sha256(pixels.tobytes()).hexdigest()


def draw_atlas(
    directory: Path,
    chain: Mapping[str, Any],
    coin: Mapping[str, str],
    laws: Sequence[dict[str, Any]],
    links: Sequence[dict[str, Any]],
) -> list[Path]:
    """Generate the cover and graphical abstracts from the instance-checked build inputs."""
    fisher = chain["directional_fisher"]
    stages = [fisher["prior"], *fisher["stages"]]
    with style.context("default"):
        plates = {
            "cover": _cover(stages),
            "coin": _coin(coin),
            "laws": _laws(laws),
            "fisher": _fisher(stages, fisher["direct"]["loss"]),
            "bridge": _bridge(links),
        }
        return [
            _save(plate.figure, directory / f"atlas-{key}.png") for key, plate in plates.items()
        ]
