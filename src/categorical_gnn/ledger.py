"""The results ledger: the single source of truth for every number in the manuscript.

``write_ledger`` and ``read_ledger`` store the dictionary built by
:func:`categorical_gnn.analysis.build_ledger` as sorted-key JSON. ``manuscript_variables``
turns it into ``UPPER_SNAKE_CASE`` tokens with display strings. ``hydrate`` replaces
``{{TOKEN}}`` placeholders in manuscript text, and ``scan_literals`` is the gate that finds
numerals typed into prose instead of injected from the ledger.

What ``scan_literals`` leaves alone, and what it does not, is stated in its docstring. The
rule is generic: any digit run in rendered prose is a literal, whatever its value.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .analysis import ARITHMETICS, LEDGER_SCHEMA_VERSION
from .placeholders import PLACEHOLDER, TOKEN_NAME, syntax_problems

UNAVAILABLE = "unavailable"
LEDGER_KEYS = ("schema_version", "models", "factorized", "enumeration", "slow", "pins", "totals")


class LedgerError(ValueError):
    """The ledger file is missing, malformed or from another schema version."""


class HydrationError(ValueError):
    """A manuscript uses a token that the ledger does not define."""


# ---------------------------------------------------------------------------------------
# Reading and writing
# ---------------------------------------------------------------------------------------


def serialize_ledger(ledger: Mapping[str, Any]) -> str:
    """The canonical text of a ledger: sorted keys, two-space indent, trailing newline."""
    return json.dumps(ledger, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write_ledger(ledger: Mapping[str, Any], path: str | Path) -> Path:
    """Write the ledger as byte-deterministic UTF-8 JSON and return the path written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(serialize_ledger(ledger).encode("utf-8"))
    return target


def read_ledger(path: str | Path) -> dict[str, Any]:
    """Read a ledger file, checking its top-level keys and schema version."""
    source = Path(path)
    try:
        raw = source.read_text(encoding="utf-8")
    except OSError as error:
        raise LedgerError(f"cannot read the ledger {source}: {error.strerror or error}") from error
    try:
        ledger = json.loads(raw)
    except json.JSONDecodeError as error:
        raise LedgerError(f"{source} is not valid JSON: {error}") from error
    if isinstance(ledger, dict) and ledger.get("schema_version") not in (
        None,
        LEDGER_SCHEMA_VERSION,
    ):
        raise LedgerError(
            f"{source} has schema version {ledger['schema_version']!r}, "
            f"expected {LEDGER_SCHEMA_VERSION}; write the ledger again"
        )
    if not isinstance(ledger, dict) or set(ledger) - {"routed_composition", "indexed"} != set(
        LEDGER_KEYS
    ):
        raise LedgerError(f"{source} does not have the ledger keys {list(LEDGER_KEYS)}")
    if ledger["schema_version"] != LEDGER_SCHEMA_VERSION:
        raise LedgerError(
            f"{source} has schema version {ledger['schema_version']!r}, "
            f"expected {LEDGER_SCHEMA_VERSION}"
        )
    return ledger


# ---------------------------------------------------------------------------------------
# Manuscript variables
# ---------------------------------------------------------------------------------------


def slug(text: str) -> str:
    """An upper-case token fragment: non-alphanumerics become single underscores."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").upper()
    if not cleaned:
        raise LedgerError(f"{text!r} has no usable characters for a token name")
    return cleaned if cleaned[0].isalpha() else f"M_{cleaned}"


def _plain(text: str) -> str:
    """One line of display text with no pipe and no dollar sign."""
    return " ".join(text.replace("|", "/").replace("$", "").split())


def _cell(text: str) -> str:
    return _plain(text) or "-"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def _put(tokens: dict[str, str], name: str, value: object) -> None:
    if not TOKEN_NAME.fullmatch(name):
        raise LedgerError(f"{name!r} is not an UPPER_SNAKE_CASE token name")
    if name in tokens:
        raise LedgerError(f"duplicate token {name}")
    text = value if name.endswith("_ROWS") else _plain(str(value))
    if not str(text).strip():
        raise LedgerError(f"token {name} has an empty value")
    tokens[name] = str(text)


def _row(*cells: str) -> str:
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def _failing_text(result: Mapping[str, Any]) -> str:
    return "; ".join(f["text"] for f in result["failing"]) or "none"


def _reading_cell(result: Mapping[str, Any]) -> str:
    return "yes" if result["stochastic_model"] else f"no: {_failing_text(result)}"


def _result_tokens(tokens: dict[str, str], prefix: str, result: Mapping[str, Any]) -> None:
    suffix = slug(result["key"])
    _put(tokens, f"{prefix}_ARCH_SEQUENTS_{suffix}", result["architecture_sequents"])
    _put(tokens, f"{prefix}_STOCH_SEQUENTS_{suffix}", result["stochastic_sequents"])
    _put(tokens, f"{prefix}_FIXED_SEQUENTS_{suffix}", result["fixed_sequents"])
    _put(tokens, f"{prefix}_ARCH_MODEL_{suffix}", _yes(result["architecture_model"]))
    _put(tokens, f"{prefix}_STOCH_MODEL_{suffix}", _yes(result["stochastic_model"]))
    _put(tokens, f"{prefix}_FIXING_HOLDS_{suffix}", _yes(result["fixing_holds"]))
    _put(tokens, f"{prefix}_FIXED_MODEL_{suffix}", _yes(result["fixed_model"]))
    _put(tokens, f"{prefix}_FAILING_COUNT_{suffix}", len(result["failing"]))
    _put(tokens, f"{prefix}_FAILING_{suffix}", _failing_text(result))
    evaluation = result["evaluation"]
    _put(
        tokens,
        f"{prefix}_LAW_{suffix}",
        "(" + ", ".join(evaluation["law"]) + ")" if evaluation else "not defined",
    )
    _put(
        tokens,
        f"{prefix}_UNPRESERVED_{suffix}",
        "; ".join(evaluation["unpreserved"]) or "none" if evaluation else "not defined",
    )


def _pin_tokens(tokens: dict[str, str], pins: Mapping[str, Any]) -> None:
    for key, label in (("gnn", "GNN"), ("fep_formal", "FEP_FORMAL")):
        pin = pins[key]
        commit = pin.get("commit") or UNAVAILABLE
        _put(tokens, f"{label}_VERSION", pin.get("version") or UNAVAILABLE)
        _put(tokens, f"{label}_REVISION", commit[:12] if commit != UNAVAILABLE else UNAVAILABLE)
        _put(tokens, f"{label}_REVISION_FULL", commit)
    _put(tokens, "PYTHON_VERSION", pins["python"]["version"])


def _model_tokens(tokens: dict[str, str], model: Mapping[str, Any]) -> None:
    prefix = slug(Path(model["file"]).stem)
    for field in (
        "name",
        "file",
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
    ):
        _put(tokens, f"{prefix}_{field.upper()}", model[field])
    _put(tokens, f"{prefix}_SHA256_SHORT", model["sha256"][:12])
    shape = model["shape"]
    _put(tokens, f"{prefix}_ENTRY_COUNT", shape["entry_count"])
    _put(tokens, f"{prefix}_SIZES", ", ".join(f"{k}={v}" for k, v in shape["sizes"].items()))
    _put(tokens, f"{prefix}_TENSORS", ", ".join(shape["tensors"]))
    for result in model["results"]:
        _result_tokens(tokens, prefix, result)
    for result in model["action_outer"] or ():
        _result_tokens(tokens, f"{prefix}_OUTER", result)


def _table_tokens(tokens: dict[str, str], ledger: Mapping[str, Any]) -> None:
    keys = [key for key, _ in ARITHMETICS]
    models = ledger["models"]
    _put(
        tokens,
        "MODEL_TABLE_ROWS",
        "\n".join(
            _row(
                m["name"],
                f"`{m['file']}`",
                str(m["variables"]),
                str(m["directed"]),
                str(m["undirected"]),
                str(m["shape"]["entry_count"]),
                m["schema_fragment"],
            )
            for m in models
        ),
    )
    law_rows = []
    for m in models:
        by_key = {r["key"]: r for r in m["results"]}
        outer = {r["key"]: r for r in m["action_outer"] or ()}
        declared = [_reading_cell(by_key[k]) for k in keys]
        action = [_reading_cell(outer[k]) if k in outer else "n/a" for k in keys]
        law_rows.append(_row(m["name"], *declared, *action))
    _put(tokens, "LAW_CHECK_ROWS", "\n".join(law_rows))
    _put(
        tokens,
        "LAW_DECLARED_ROWS",
        "\n".join(_row(m["name"], *(_reading_cell(r) for r in m["results"])) for m in models),
    )
    outer_rows = [
        _row(m["name"], *(_reading_cell(r) for r in m["action_outer"]))
        for m in models
        if m["action_outer"]
    ]
    _put(tokens, "LAW_OUTER_ROWS", "\n".join(outer_rows) or _row("none", "-", "-", "-"))

    def failing_laws(result: Mapping[str, Any]) -> str:
        evaluation = result["evaluation"]
        return "; ".join(evaluation["unpreserved"]) or "none" if evaluation else "-"

    summary_rows = []
    for m in models:
        by_key = {r["key"]: r for r in m["results"]}
        exact_key, rational_key = keys[0], keys[-1]
        rational = by_key[rational_key]["evaluation"]
        summary_rows.append(
            _row(
                m["name"],
                "(" + ", ".join(rational["law"]) + ")" if rational else "not defined",
                failing_laws(by_key[rational_key]),
                failing_laws(by_key[exact_key]),
            )
        )
    _put(tokens, "PREDICTION_SUMMARY_ROWS", "\n".join(summary_rows))
    prediction_rows = [
        _row(
            m["name"],
            r["name"],
            "(" + ", ".join(r["evaluation"]["law"]) + ")" if r["evaluation"] else "not defined",
            "; ".join(r["evaluation"]["unpreserved"]) or "none" if r["evaluation"] else "-",
        )
        for m in models
        for r in m["results"]
    ]
    _put(tokens, "PREDICTION_ROWS", "\n".join(prediction_rows))
    _put(
        tokens,
        "ENUMERATION_ROWS",
        "\n".join(
            _row(
                f"`{c['id']}`", c["statement"], c["observed"], "passed" if c["passed"] else "FAILED"
            )
            for c in ledger["enumeration"]
        ),
    )


def manuscript_variables(ledger: Mapping[str, Any]) -> dict[str, str]:
    """Map every token the manuscript may cite to its display string.

    Token names match ``[A-Z][A-Z0-9_]*`` and are unique. Every value is non-empty and
    has no ``|`` or ``$``, except the ``*_ROWS`` tokens, which hold ready-made pipe-table
    rows joined by newlines and whose cells have neither character. Per-model tokens start
    with the upper-case slug of the model file stem, such as ``HMM_BASELINE_``. Per
    arithmetic tokens end with ``FLOAT64``, ``FLOAT64_TOL`` or ``RATIONALS``.
    """
    tokens: dict[str, str] = {}
    totals = ledger["totals"]
    _put(tokens, "LEDGER_SCHEMA_VERSION", ledger["schema_version"])
    _put(tokens, "MODEL_COUNT", totals["models"])
    _put(tokens, "ENUM_COUNT", totals["enumeration_checks"])
    _put(tokens, "ENUM_PASSED_COUNT", totals["enumeration_passed"])
    _put(tokens, "ENUM_FAILED_COUNT", totals["enumeration_checks"] - totals["enumeration_passed"])
    _pin_tokens(tokens, ledger["pins"])
    for key, counts in totals["per_arithmetic"].items():
        for field, count in counts.items():
            _put(tokens, f"TOTAL_{field.upper()}_{slug(key)}", count)
    for model in ledger["models"]:
        _model_tokens(tokens, model)
    for family in ledger.get("indexed", []):
        prefix = f"INDEXED_{slug(Path(family['file']).stem)}"
        _put(tokens, f"{prefix}_DEFECT_COUNT", family["defect_count"])
        for index, defect in enumerate(family["defects"]):
            _put(tokens, f"{prefix}_DEFECT_{index}_MASS", defect["total"])
    for check in ledger["enumeration"]:
        _check_tokens(tokens, check)
    if ledger["slow"] is not None:
        _put(tokens, "SLOW_SOURCE_SHA256_SHORT", ledger["slow"]["source_sha256"][:12])
        for check in ledger["slow"]["checks"]:
            _check_tokens(tokens, check)
    if chain := ledger.get("routed_composition"):
        if chain["status"] != "passed":
            raise LedgerError(f"routed composition check did not pass: {chain['status']}")
        _put(tokens, "CHAIN_DIRECT", ", ".join(chain["direct"]))
        _put(tokens, "CHAIN_STAGED", ", ".join(chain["staged"]))
        _put(tokens, "CHAIN_LABELS", ", ".join(chain["labels"]))
        _put(tokens, "CHAIN_MANIFEST_DIGEST", chain["manifest_sha256"][:12])
        if "directional_fisher" in chain:
            fisher = chain["directional_fisher"]
            if fisher["status"] != "passed":
                raise LedgerError("routed Fisher check did not pass")
            _put(tokens, "CHAIN_DIRECTION", ", ".join(fisher["prior"]["direction"]))
            _put(tokens, "CHAIN_PRIOR_INFORMATION", fisher["prior"]["information"])
            for index, stage in enumerate(fisher["stages"], start=1):
                _put(tokens, f"CHAIN_STAGE_{index}_INFORMATION", stage["information"])
            _put(tokens, "CHAIN_TOTAL_LOSS", fisher["direct"]["loss"])
    _table_tokens(tokens, ledger)
    return tokens


def _check_tokens(tokens: dict[str, str], check: Mapping[str, Any]) -> None:
    prefix = f"ENUM_{slug(check['id'])}"
    _put(tokens, f"{prefix}_STATEMENT", check["statement"])
    _put(tokens, f"{prefix}_SCOPE", check["scope"])
    _put(tokens, f"{prefix}_EXPECTED", check["expected"])
    _put(tokens, f"{prefix}_OBSERVED", check["observed"])
    _put(tokens, f"{prefix}_STATUS", "passed" if check["passed"] else "failed")


def hydrate(text: str, variables: Mapping[str, str]) -> tuple[str, list[str]]:
    """Replace every canonical ``{{TOKEN}}`` with its value, in a single pass.

    Syntax is the shared manuscript contract: no whitespace inside the braces, an
    ``UPPER_SNAKE_CASE`` name, and no malformed or unmatched ``{{`` or ``}}`` delimiters.
    Returns the new text and the sorted list of distinct tokens used. A value is inserted
    as is, so a value containing ``{{`` is not expanded again. Raises
    :class:`HydrationError` for malformed placeholders or every unknown or empty token.
    """
    if problems := syntax_problems(text):
        raise HydrationError("; ".join(problems))
    used: set[str] = set()
    unknown: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if variables.get(name, "").strip():
            used.add(name)
            return variables[name]
        unknown.add(name)
        return match.group(0)

    result = PLACEHOLDER.sub(replace, text)
    if unknown:
        raise HydrationError(f"unknown tokens: {', '.join(sorted(unknown))}")
    return result, sorted(used)


# ---------------------------------------------------------------------------------------
# The typed-number gate
# ---------------------------------------------------------------------------------------

_DIGIT = (
    r"[\d\u00b2\u00b3\u00b9\u00bc-\u00be\u2070\u2074-\u2079\u2080-\u2089\u2150-\u2189\u2460-\u249b]"
)
NUMERAL = re.compile(rf"{_DIGIT}+(?:,\d{{3}})*(?:\.{_DIGIT}+)*(?:[eE][+-]?\d+)?")

_FENCE_OPEN = re.compile(r"^\s{0,3}(`{3,}|~{3,})(?!.*`)")
_MATH_ENVIRONMENT = re.compile(
    r"\\begin\{(equation|align|alignat|flalign|gather|multline|eqnarray|displaymath|math)(\*?)\}"
)
_CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
_COMMENT_SPAN = re.compile(r"<!--.*?-->")
_DISPLAY_MATH = re.compile(r"(?<!\\)\$\$.+?(?<!\\)\$\$")
_INLINE_MATH = re.compile(r"(?<![\\$])\$(?![\s$])(?:\\.|[^$\\\n])+?(?<![\s\\])\$(?!\d)")
_FOOTNOTE = re.compile(r"\[\^[^\]\n]*\]")
_DEFINITION = re.compile(
    r"^\s{0,3}\[(?!\^)[^\]\n]+\]:\s*(?![\d.,]+\s*$)(?:<[^>\n]*>|\S+)"
    r"(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^()\n]*\)))?\s*$"
)
_LIST_MARKER = re.compile(r"^(?:\s*(?:>|[-*+]))*\s*\d{1,9}[.)](?=\s)")
_HEADING_NUMBER = re.compile(r"^(\s{0,3}#{1,6}\s+)\d+(?:\.\d+)*\.?(?=\s)")
_HTML_TAG = re.compile(
    r"</?[A-Za-z][A-Za-z0-9-]*"
    r"(?:\s+[A-Za-z_:][\w:.-]*(?:\s*=\s*(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s\"'<>=`]+))?)*"
    r"\s*/?>"
)
_LINK_TARGET = re.compile(r"(?<=\])\((?:[^()\n]|\([^()\n]*\))*\)")
_REFERENCE_LABEL = re.compile(r"(?<=\])\[[^\]\n]*\]")
_URL = re.compile(r"(?i)\b(?:https?|ftp|file)://[^\s<>\"]+|\bwww\.[^\s<>\"]+|<mailto:[^>\s]*>")
_LATEX_REFERENCE = re.compile(
    r"(\\(?:[A-Za-z]*cite[A-Za-z]*|[A-Za-z]*ref|label)\*?)((?:\[[^\]\n]*\])*)(\{[^{}\n]*\})"
)
_ATTRIBUTES = re.compile(r"\{\s*(?:[#.:][^{}\n]*|[^{}\n]*=[^{}\n]*)\}")
_CITATION_GROUP = re.compile(r"\[[^\[\]\n]*(?<![\w\\])@\w[^\[\]\n]*\]")
_CITATION_KEY = re.compile(r"(?<![\w@\\])@\w(?:[\w:.#%&+?<>~/-]*\w)?")


def _blank(pattern: re.Pattern[str], line: str) -> str:
    return pattern.sub(lambda m: " " * len(m.group(0)), line)


def _unescaped(marker: str, line: str, start: int = 0) -> int:
    """The index of the first occurrence of ``marker`` not preceded by a backslash."""
    index = line.find(marker, start)
    while index > 0 and line[index - 1] == "\\":
        index = line.find(marker, index + 1)
    return index


def scan_literals(text: str, allow: Iterable[str] = ()) -> list[tuple[int, str]]:
    """Find numerals typed into manuscript prose, as ``(line number, literal)`` pairs.

    A literal is any run of digits with its decimal part, thousands groups and exponent,
    such as ``7``, ``0.05``, ``1,024`` or ``1e-6``. No value is special. The scan blanks
    out the contexts below and reports every digit run that remains.

    Exempt:

    * canonical ``{{TOKEN}}`` placeholders, with no whitespace inside the braces.
    * Fenced code blocks (backtick or tilde fences) and inline code spans.
    * Math: inline ``$...$`` (a closing dollar sign is not followed by a digit and the
      content does not start or end with a space, so "$5 and $10" is two literals),
      inline and multi-line ``$$...$$``, and the LaTeX math environments ``equation``,
      ``align``, ``gather`` and similar.
    * Citation keys and cross-reference labels: ``@key``, ``@sec:x``, ``@eq:x``; attribute
      blocks ``{#id}``, ``{.class}`` and ``{key=value}``; the argument of LaTeX
      ``\\cite``, ``\\ref`` and ``\\label`` commands (their optional ``[...]``
      arguments, such as a page, are prose and are scanned).
    * Bracketed citations with their locators, such as ``[@key, Theorem 3.1]`` or
      ``[@a, p. 33; @b]``. A locator points into the numbering of the cited source, as
      a cross-reference label points into this one, and is not a result of this work.
    * URLs, link and image targets, reference-style link labels and definitions (a
      destination with an optional title, so ``[Result]: 12 of 15`` is prose), and
      footnote labels.
    * HTML comments and well-formed HTML tags with their attributes. Text that only looks
      like a tag, as in ``n<m and 5 > 3``, is prose.
    * Ordered-list markers (``3.`` or ``3)`` at the start of an item) and the leading
      section number of a heading line (``## 3.2 Results``). A heading that starts with a
      count, as in ``## 7 models``, is indistinguishable from a numbered one and is exempt.
    * A literal that equals an entry of ``allow``, compared as exact text.

    Not exempt: YAML front matter, years, page numbers, DOIs and arXiv identifiers in
    prose, "Section 3" style references typed by number, digits inside words such as
    ``float64``, the alt text of images, table cells, and indented code blocks. Number
    words are not digits and are not reported. Contexts that span lines are recognized
    for fenced code, HTML comments, ``$$`` blocks and math environments only.
    """
    allowed = frozenset(allow)
    found: list[tuple[int, str]] = []
    fence: str | None = None
    in_comment = False
    math_close: str | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        if fence is not None:
            closing = re.match(r"^\s{0,3}(`{3,}|~{3,})\s*$", raw)
            if closing and closing.group(1)[0] == fence[0] and len(closing.group(1)) >= len(fence):
                fence = None
            continue
        opening = _FENCE_OPEN.match(raw)
        if opening:
            fence = opening.group(1)
            continue
        line = raw
        if in_comment:
            end = line.find("-->")
            if end < 0:
                continue
            line = " " * (end + 3) + line[end + 3 :]
            in_comment = False
        if math_close is not None:
            end = line.find(math_close)
            if end < 0:
                continue
            line = " " * (end + len(math_close)) + line[end + len(math_close) :]
            math_close = None
        line = _blank(PLACEHOLDER, line)
        line = _blank(_CODE_SPAN, line)
        line = _blank(_COMMENT_SPAN, line)
        start = line.find("<!--")
        if start >= 0:
            line, in_comment = line[:start], True
        line = _blank(_DISPLAY_MATH, line)
        start = _unescaped("$$", line)
        environment = _MATH_ENVIRONMENT.search(line)
        if start >= 0:
            line, math_close = line[:start], "$$"
        elif environment:
            line = line[: environment.start()]
            math_close = f"\\end{{{environment.group(1)}{environment.group(2)}}}"
        line = _blank(_INLINE_MATH, line)
        line = _blank(_DEFINITION, line)
        line = _blank(_FOOTNOTE, line)
        line = _blank(_LIST_MARKER, line)
        line = _HEADING_NUMBER.sub(
            lambda m: m.group(1) + " " * (len(m.group(0)) - len(m.group(1))), line
        )
        line = _LATEX_REFERENCE.sub(
            lambda m: " " * len(m.group(1)) + m.group(2) + " " * len(m.group(3)), line
        )
        for pattern in (
            _HTML_TAG,
            _LINK_TARGET,
            _REFERENCE_LABEL,
            _URL,
            _ATTRIBUTES,
            _CITATION_GROUP,
            _CITATION_KEY,
        ):
            line = _blank(pattern, line)
        found.extend(
            (number, literal)
            for literal in (m.group(0) for m in NUMERAL.finditer(line))
            if literal not in allowed
        )
    return found
