"""Render terms, formulae, sequents, signatures and theories for people.

Two back ends share one renderer: unicode text, and LaTeX for math mode (pandoc with
XeLaTeX). The renderer is a presentation layer. It does not parse, simplify or
normalize anything, and it never changes the structure of a term.

Conventions:

* ``add`` and ``mul`` of two arguments print infix, ``+`` and ``·`` (``\\cdot``), with the
  fewest parentheses that keep the tree. Both operators are read as left folds, so
  ``add(add(a, b), c)`` prints ``a + b + c`` and ``add(a, add(b, c))`` prints
  ``a + (b + c)``. The bracketing is part of the theory, because floating point
  addition is not associative (see ``generative.fold_add``).
* A constant named ``S:s0`` prints as its element name, ``s₀`` (``s_{0}``). The sort is
  not printed, so two sorts that share an element name print alike: use
  :func:`constant_collisions` to list such pairs for a signature. ``R:0.9`` prints
  ``0.9`` and ``R:Fraction(1, 2)`` prints ``1/2`` (``\\tfrac{1}{2}``). The arithmetic's own
  ``zero`` and ``one`` print ``𝟎`` and ``𝟏`` (``\\mathbf{0}``, ``\\mathbf{1}``), which keeps
  them apart from the elements ``R:0`` and ``R:1``.
* ``nonneg(t)`` prints ``t ≥ 0``. ``unit(t)`` prints ``unit(t)`` and never ``t = 1``,
  because under a tolerance ``unit`` is not equality with one.
* A sequent prints ``φ ⊢_{x:S, o:O} ψ``; an empty context is omitted.
* Names are printed as they are, so a variable ``s0`` and the constant ``S:s0`` print
  alike, and so do the constants of an index sort ``I`` and the variables ``i0``,
  ``i1`` of the law sequents. :func:`constant_collisions` checks constants against
  each other only; keep variable names apart from element names.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NamedTuple

from .logic import (
    And,
    Bottom,
    Eq,
    Exists,
    Formula,
    LogicError,
    Or,
    Pred,
    Sequent,
    Signature,
    Term,
    Theory,
    Top,
    Var,
)

_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_EXPONENT = re.compile(r"(-?[0-9]+(?:\.[0-9]+)?)[eE]([+-]?[0-9]+)")
_FRACTION = re.compile(r"Fraction\((-?[0-9]+), ([0-9]+)\)")
_INDEXED = re.compile(r"([A-Za-z]+)([0-9]+)")

_LATEX_ESCAPES = {
    "_": r"\_",
    "%": r"\%",
    "#": r"\#",
    "&": r"\&",
    "$": r"\$",
    "{": r"\{",
    "}": r"\}",
    "~": r"\text{\textasciitilde{}}",
    "^": r"\text{\textasciicircum{}}",
    "\\": r"\text{\textbackslash{}}",
    "|": r"\vert{}",
    "'": r"\prime{}",
    '"': r'\text{"}',
}

# Precedence of term and formula constructors, loosest first.
_ADD, _MUL = 1, 2
_EXISTS, _OR, _AND, _ATOM = 1, 2, 3, 4

UNNAMED = "(unnamed)"
"""The family reported for a sequent whose name is empty."""


class FamilyListing(NamedTuple):
    """One family of sequents: its name, its full size and the rendered sequents.

    When the rendering was truncated, the last entry of ``rendered`` is a note of the
    form ``… 7 more (showing 3 of 10)``; :func:`is_truncation_note` recognizes it.
    """

    family: str
    total: int
    rendered: list[str]


class _Renderer:
    """The shared rendering logic. ``latex`` selects the back end."""

    def __init__(self, latex: bool) -> None:
        self.latex = latex
        self.cdot = r" \cdot " if latex else " · "
        self.wedge = r" \wedge " if latex else " ∧ "
        self.vee = r" \vee " if latex else " ∨ "
        self.top = r"\top" if latex else "⊤"
        self.bottom = r"\bot" if latex else "⊥"
        self.zero = r"\mathbf{0}" if latex else "𝟎"
        self.one = r"\mathbf{1}" if latex else "𝟏"

    # -- names -------------------------------------------------------------------

    def mathrm(self, name: str) -> str:
        """A name set upright in math mode, with every special character escaped."""
        pieces = []
        for char in name:
            if char in _LATEX_ESCAPES:
                pieces.append(_LATEX_ESCAPES[char])
            elif char.isspace():
                pieces.append(r"\ ")
            else:
                pieces.append(char)
        return r"\mathrm{" + "".join(pieces) + "}"

    def ident(self, name: str) -> str:
        """A variable, sort, operation or element name, with trailing digits subscripted."""
        indexed = _INDEXED.fullmatch(name)
        if not self.latex:
            if indexed:
                return indexed.group(1) + indexed.group(2).translate(_SUBSCRIPTS)
            return name
        if len(name) == 1 and name.isascii() and name.isalpha():
            return name
        if indexed:
            letters, digits = indexed.groups()
            base = letters if len(letters) == 1 else self.mathrm(letters)
            return f"{base}_{{{digits}}}"
        return self.mathrm(name)

    def number(self, text: str) -> str:
        """A numeral written by Python's ``repr``. Exponent notation is typeset."""
        exponent = _EXPONENT.fullmatch(text)
        if self.latex and exponent:
            mantissa, power = exponent.groups()
            return rf"{mantissa} \times 10^{{{power}}}"
        return text

    def element(self, text: str) -> tuple[str, bool, bool]:
        """Render an element name; also report whether it is negative and whether a fraction."""
        fraction = _FRACTION.fullmatch(text)
        if fraction:
            numerator, denominator = fraction.groups()
            negative = numerator.startswith("-")
            if denominator == "1":
                return self.number(numerator), negative, False
            magnitude = numerator.lstrip("-")
            if self.latex:
                body = rf"\tfrac{{{magnitude}}}{{{denominator}}}"
                return ("-" if negative else "") + body, negative, True
            return f"{numerator}/{denominator}", negative, True
        if _NUMBER.fullmatch(text):
            return self.number(text), text.startswith("-"), False
        return self.ident(text), False, False

    def constant(self, name: str) -> tuple[str, bool, bool]:
        """Render a constant symbol: ``(text, is_negative, is_fraction)``."""
        if name == "zero":
            return self.zero, False, False
        if name == "one":
            return self.one, False, False
        _sort, separator, text = name.partition(":")
        if not separator:
            return self.ident(name), False, False
        return self.element(text)

    # -- terms -------------------------------------------------------------------

    def term(self, term: Term, parent: int = 0, right: bool = False) -> str:
        if isinstance(term, Var):
            return self.ident(term.name)
        if not term.args:
            text, negative, fraction = self.constant(term.op)
            if (negative and parent) or (fraction and parent == _MUL):
                return f"({text})"
            return text
        if term.op in ("add", "mul") and len(term.args) == 2:
            precedence = _ADD if term.op == "add" else _MUL
            symbol = " + " if term.op == "add" else self.cdot
            left = self.term(term.args[0], precedence, False)
            rest = self.term(term.args[1], precedence, True)
            text = f"{left}{symbol}{rest}"
            if precedence < parent or (precedence == parent and right):
                return f"({text})"
            return text
        arguments = ", ".join(self.term(arg) for arg in term.args)
        return f"{self.ident(term.op)}({arguments})"

    # -- formulae ----------------------------------------------------------------

    def formula(self, formula: Formula, need: int = 0) -> str:
        level, text = self._formula(formula)
        return f"({text})" if level < need else text

    def _formula(self, formula: Formula) -> tuple[int, str]:
        match formula:
            case Top():
                return _ATOM, self.top
            case Bottom():
                return _ATOM, self.bottom
            case Eq(left, right):
                return _ATOM, f"{self.term(left)} = {self.term(right)}"
            case Pred(name, args):
                return _ATOM, self._predicate(name, args)
            case And(parts):
                if not parts:
                    return _ATOM, self.top
                if len(parts) == 1:
                    return self._formula(parts[0])
                return _AND, self.wedge.join(self.formula(p, _ATOM) for p in parts)
            case Or(parts):
                if not parts:
                    return _ATOM, self.bottom
                if len(parts) == 1:
                    return self._formula(parts[0])
                return _OR, self.vee.join(self.formula(p, _AND) for p in parts)
            case Exists(var, body):
                head = f"{self.ident(var.name)}:{self.ident(var.sort)}"
                if self.latex:
                    return _EXISTS, rf"\exists {head}.\, {self.formula(body)}"
                return _EXISTS, f"∃{head}. {self.formula(body)}"
        raise LogicError(f"not a coherent formula: {formula!r}")

    def _predicate(self, name: str, args: tuple[Term, ...]) -> str:
        if name == "nonneg" and len(args) == 1:
            geq = r" \geq 0" if self.latex else " ≥ 0"
            return self.term(args[0]) + geq
        label = self.ident(name)
        if not args:
            return label
        return f"{label}({', '.join(self.term(arg) for arg in args)})"

    # -- sequents ----------------------------------------------------------------

    def context(self, variables: Sequence[Var]) -> str:
        separator = r",\," if self.latex else ", "
        return separator.join(f"{self.ident(v.name)}:{self.ident(v.sort)}" for v in variables)

    def sequent(self, sequent: Sequent) -> str:
        turnstile = r"\vdash" if self.latex else "⊢"
        if sequent.context:
            turnstile += f"_{{{self.context(sequent.context)}}}"
        return f"{self.formula(sequent.premise)} {turnstile} {self.formula(sequent.conclusion)}"

    # -- signatures --------------------------------------------------------------

    def signature_rows(self, signature: Signature, limit: int | None) -> list[tuple[str, str]]:
        """Rows of ``(label, content)`` for a signature, already typeset for this back end."""
        times = r" \times " if self.latex else " × "
        arrow = r" \to " if self.latex else " → "
        subset = r"\subseteq " if self.latex else "⊆ "
        rows = [(self.word("sorts"), ", ".join(self.ident(s) for s in signature.sorts))]
        constants: dict[str, list[str]] = {}
        for op in signature.operations:
            if not op.args:
                constants.setdefault(op.result, []).append(self.constant(op.name)[0])
        for sort, names in constants.items():
            shown = names if limit is None else names[:limit]
            text = ", ".join(shown)
            if len(shown) < len(names):
                note = self.remark(len(names) - len(shown), len(shown), len(names))
                text = f"{text}, {note}" if text else note
            rows.append((self.word("constants", self.ident(sort)), text))
        for op in signature.operations:
            if op.args:
                domain = times.join(self.ident(s) for s in op.args)
                rows.append((self.ident(op.name), f"{domain}{arrow}{self.ident(op.result)}"))
        for pred in signature.predicates:
            domain = times.join(self.ident(s) for s in pred.args) if pred.args else "()"
            rows.append((self.ident(pred.name), subset + domain))
        return rows

    def word(self, word: str, sort: str = "") -> str:
        """A row label made of a word and optionally a sort."""
        if self.latex:
            return rf"\mathrm{{{word}}}" + (rf"\ {sort}" if sort else "")
        return f"{word} {sort}" if sort else word

    def remark(self, omitted: int, shown: int, count: int) -> str:
        """The note that a list of constants was cut short."""
        if self.latex:
            return rf"\ldots\ \mathrm{{{omitted}\ more\ (showing\ {shown}\ of\ {count})}}"
        return f"… {omitted} more (showing {shown} of {count})"


_TEXT = _Renderer(latex=False)
_LATEX = _Renderer(latex=True)


def term_text(term: Term) -> str:
    """Render a term as unicode text."""
    return _TEXT.term(term)


def term_latex(term: Term) -> str:
    """Render a term for LaTeX math mode."""
    return _LATEX.term(term)


def formula_text(formula: Formula) -> str:
    """Render a coherent formula as unicode text."""
    return _TEXT.formula(formula)


def formula_latex(formula: Formula) -> str:
    """Render a coherent formula for LaTeX math mode."""
    return _LATEX.formula(formula)


def sequent_text(sequent: Sequent) -> str:
    """Render a sequent as ``φ ⊢_{x:S} ψ``. The sequent's name is not part of the text."""
    return _TEXT.sequent(sequent)


def sequent_latex(sequent: Sequent) -> str:
    """Render a sequent for LaTeX math mode."""
    return _LATEX.sequent(sequent)


def signature_text(signature: Signature, *, limit_constants: int | None = None) -> str:
    """List sorts, constants (grouped by sort), operations and predicates, one per line.

    ``limit_constants`` shows that many constants per sort and states how many it left
    out; ``None`` shows all of them.
    """
    rows = _TEXT.signature_rows(signature, _check_limit(limit_constants))
    return "\n".join(f"{label}: {content}" for label, content in rows)


def signature_latex(signature: Signature, *, limit_constants: int | None = None) -> str:
    """The same listing as a LaTeX ``array`` for math mode."""
    rows = _LATEX.signature_rows(signature, _check_limit(limit_constants))
    body = " \\\\\n".join(f"{label} & {content}" for label, content in rows)
    return "\\begin{array}{ll}\n" + body + "\n\\end{array}"


def constant_collisions(signature: Signature, *, latex: bool = False) -> list[list[str]]:
    """Groups of constant symbols of a signature that print identically.

    Each group lists the symbol names. An empty result means that, over this
    signature, distinct closed terms built from these constants print distinctly.
    """
    renderer = _LATEX if latex else _TEXT
    groups: dict[str, list[str]] = {}
    for op in signature.operations:
        if not op.args:
            groups.setdefault(renderer.constant(op.name)[0], []).append(op.name)
    return [names for names in groups.values() if len(names) > 1]


def _check_limit(limit: int | None) -> int | None:
    if limit is not None and limit < 0:
        raise ValueError("a limit must be non-negative")
    return limit


# -- theories -------------------------------------------------------------------


def sequent_family(sequent: Sequent) -> str:
    """The family of a sequent: its name up to the first colon."""
    return sequent.name.partition(":")[0] or UNNAMED


def _families(
    theory: Theory, families: Sequence[str] | None, limit: int | None, latex: bool
) -> list[tuple[str, int, list[str], int]]:
    """Group sequents by family: ``(family, count, rendered, omitted)``."""
    limit = _check_limit(limit)
    grouped: dict[str, list[Sequent]] = {}
    for sequent in theory.sequents:
        grouped.setdefault(sequent_family(sequent), []).append(sequent)
    chosen = list(grouped) if families is None else list(dict.fromkeys(families))
    render = sequent_latex if latex else sequent_text
    result = []
    for family in chosen:
        members = grouped.get(family, [])
        shown = members if limit is None else members[:limit]
        result.append((family, len(members), [render(s) for s in shown], len(members) - len(shown)))
    return result


def _note(omitted: int, shown: int, count: int) -> str:
    return f"… {omitted} more (showing {shown} of {count})"


def is_truncation_note(text: str) -> bool:
    """Whether an entry of a :class:`FamilyListing` is the truncation note."""
    return re.fullmatch(r"… [0-9]+ more \(showing [0-9]+ of [0-9]+\)", text) is not None


def theory_listing(
    theory: Theory,
    *,
    families: Sequence[str] | None = None,
    limit_per_family: int | None = None,
    latex: bool = False,
) -> list[FamilyListing]:
    """Group the sequents of a theory by family, with explicit counts.

    The family of a sequent is the part of its name before the first colon
    (``closure``, ``distinct``, ``table``, ``holds``, ``fails``, ``nonneg``, ``unit``,
    ``fix``, ``tie``, ``point`` and so on); an empty name has the family
    :data:`UNNAMED`. Families appear in order of first use, or in the order of
    ``families`` when it is given, in which case a family the theory lacks is reported
    with count zero. Each entry holds the full count of the family and the rendered
    sequents. If ``limit_per_family`` cuts a family short, the last rendered entry is
    a note giving how many sequents were left out, so truncation is always visible in
    the data. LaTeX output is for math mode, without delimiters.
    """
    listing = []
    for family, count, rendered, omitted in _families(theory, families, limit_per_family, latex):
        if omitted:
            rendered = [*rendered, _note(omitted, len(rendered), count)]
        listing.append(FamilyListing(family, count, rendered))
    return listing


def _markdown_text(text: str) -> str:
    """Escape plain text for a pipe-table cell."""
    escaped = []
    for char in text:
        escaped.append("\\" + char if char in "\\|$`*_<>[]#" else char)
    return "".join(escaped)


def theory_markdown(
    theory: Theory,
    *,
    families: Sequence[str] | None = None,
    limit_per_family: int | None = 3,
) -> str:
    """A pipe table of the theory's families for a pandoc manuscript.

    Columns are the family, the full number of sequents in it and the first sequents as
    inline LaTeX math (``$...$``). A pipe inside math is written ``\\|`` and a dollar
    sign in a name is escaped by the LaTeX renderer, so a cell never ends early. When
    a family is cut short the cell ends with a plain-text note of how many sequents
    were left out. If every family is listed, a final row gives the total, which equals
    ``len(theory.sequents)``.
    """
    # Pandoc takes relative column widths from the dashes of a table whose rows run long.
    rows = ["| family | count | sequents |", "|:----|----:|:--------------------------------|"]
    total = 0
    for family, count, rendered, omitted in _families(theory, families, limit_per_family, True):
        total += count
        cells = [f"${math.strip()}$" for math in rendered]
        if omitted:
            cells.append(_markdown_text(_note(omitted, len(rendered), count)))
        body = "; ".join(cells).replace("|", r"\|")
        rows.append(f"| {_markdown_text(family)} | {count} | {body} |")
    if families is None:
        rows.append(f"| total | {total} | |")
    return "\n".join(rows)
