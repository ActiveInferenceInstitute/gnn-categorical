"""This repository's Lean library: what it proves, and checks that the record is honest.

The library under ``lean/`` proves statements the manuscript makes, each in a stated
scope. Building it needs the Lean toolchain and Mathlib, which the Python test suite
does not assume. This module checks everything that can be checked without Lean: each
mapped declaration is declared in its file, the sources contain no placeholder or
axiom, the build receipt's digests match the files on disk, and the receipt reports
only the three standard axioms. It also reads the Lean definition of the grid
arithmetic so that a test can compare it, entry by entry, with the Python one.

A statement has the status "lean-checked" only while :func:`verify` returns no
problems. The check that the receipt was produced by a real build is the receipt
itself; rebuilding is ``cd lean && lake exe cache get && lake build``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import yaml

from .fep_formal_bridge import lean_declarations, resolve_python

ROOT = Path(__file__).resolve().parents[2]
LEAN_ROOT = ROOT / "lean"
STATEMENTS = Path(__file__).with_name("data") / "lean_statements.yaml"
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN = re.compile(r"\b(sorry|admit|native_decide|sorryAx)\b|^\s*axiom\b", re.MULTILINE)
GRID_ELEMENTS = ("zero", "half", "one", "over")


class LeanLibraryError(ValueError):
    """The Lean library or its record cannot be read."""


@dataclass(frozen=True)
class LeanStatement:
    """One manuscript statement with the Lean declaration that proves a form of it."""

    id: str
    manuscript: str
    lean_declaration: str
    lean_file: str
    python: str
    scope: str


def load_statements(path: Path = STATEMENTS) -> tuple[LeanStatement, ...]:
    """Read the statement map."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return tuple(LeanStatement(**entry) for entry in data["entries"])
    except (KeyError, TypeError) as error:
        raise LeanLibraryError(f"{path.name} is not a statement map: {error}") from error


def pins(path: Path = STATEMENTS) -> dict[str, str]:
    """The toolchain and Mathlib revision the statement map was written against."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {"toolchain": data["toolchain"], "mathlib_revision": data["mathlib_revision"]}


def strip_comments(source: str) -> str:
    """Remove Lean block comments, including nested ones, and line comments."""
    out: list[str] = []
    depth = index = 0
    while index < len(source):
        pair = source[index : index + 2]
        if pair == "/-":
            depth += 1
            index += 2
        elif pair == "-/" and depth:
            depth -= 1
            index += 2
        elif depth:
            if source[index] == "\n":
                out.append("\n")
            index += 1
        elif pair == "--":
            end = source.find("\n", index)
            index = len(source) if end < 0 else end
        else:
            out.append(source[index])
            index += 1
    return "".join(out)


def source_files(root: Path = LEAN_ROOT) -> list[Path]:
    """The library's Lean sources: the root module and everything under its directory."""
    files = sorted((root / "CategoricalGnn").glob("**/*.lean"))
    return [*files, root / "CategoricalGnn.lean"]


def forbidden_tokens(root: Path = LEAN_ROOT) -> list[str]:
    """Every placeholder, unchecked tactic or axiom declaration in the library's code."""
    found = []
    for path in source_files(root):
        code = strip_comments(path.read_text(encoding="utf-8"))
        for match in FORBIDDEN.finditer(code):
            line = code.count("\n", 0, match.start()) + 1
            found.append(f"{path.relative_to(root)}:{line}: {match.group(0).strip()}")
    return found


def read_receipt(root: Path = LEAN_ROOT) -> dict[str, Any]:
    """Read the build receipt."""
    path = root / "build-receipt.json"
    if not path.is_file():
        raise LeanLibraryError("the Lean library has no build receipt")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


THEOREM_LINE = re.compile(
    r"^'(.+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])\s*$",
    re.MULTILINE,
)


def write_receipt(build_log: Path, root: Path = LEAN_ROOT) -> dict[str, Any]:
    """Regenerate ``build-receipt.json`` from a completed ``lake build`` and audit.

    Needs, under ``root``: ``lake-manifest.json`` (for the Mathlib and FepSketches
    revisions), ``Audit.lean`` (the declarations it prints axioms for) and
    ``audit-output.txt`` (the output of ``lake env lean Audit.lean``), already written by
    a real build; this function does not invoke Lean. ``build_log`` is the captured
    output of that build (``lake build > build_log``), read only for its last two lines
    and whether any line mentions a warning. ``mathlib_tag`` is carried over from the
    existing receipt, since it names a release line rather than a revision. Raises
    :class:`LeanLibraryError` if the declarations audited do not match ``Audit.lean``, or
    if a needed file is missing.
    """
    old = read_receipt(root)
    manifest = json.loads((root / "lake-manifest.json").read_text(encoding="utf-8"))
    revisions = {package["name"]: package["rev"] for package in manifest["packages"]}
    audit = (root / "audit-output.txt").read_text(encoding="utf-8")
    theorems = {
        match[1]: [axiom.strip() for axiom in (match[2] or "").split(",") if axiom.strip()]
        for match in THEOREM_LINE.finditer(audit)
    }
    wanted = re.findall(r"^#print axioms (\S+)", (root / "Audit.lean").read_text("utf-8"), re.M)
    if list(theorems) != wanted:
        raise LeanLibraryError(
            f"audit-output.txt does not match Audit.lean: {sorted(set(wanted) ^ set(theorems))}"
        )
    files = {
        str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.relative_to(root).parts[0] != ".lake"
        and path.name != "build-receipt.json"
    }
    if not build_log.is_file():
        raise LeanLibraryError(f"no build log at {build_log}")
    build_lines = build_log.read_text(encoding="utf-8").splitlines()
    counts = {str(path.relative_to(root)): 0 for path in source_files(root)}
    for where in forbidden_tokens(root):
        counts[where.split(":")[0]] += 1
    receipt = {
        "lean_toolchain": (root / "lean-toolchain").read_text(encoding="utf-8").strip(),
        "mathlib_tag": old["mathlib_tag"],
        "mathlib_rev": revisions["mathlib"],
        "fep_formal_rev": revisions["FepSketches"],
        "files": files,
        "theorems": theorems,
        "forbidden_token_counts": dict(sorted(counts.items())),
        "forbidden_token_total": sum(counts.values()),
        "lake_build_final_lines": build_lines[-2:],
        "build_had_warnings": any("warning" in line for line in build_lines),
        "build_command": "lake build (Mathlib oleans from lake exe cache get; Lake replays "
        "the stored log of every module it does not rebuild)",
    }
    (root / "build-receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return receipt


def verify(root: Path = LEAN_ROOT, statements: Path = STATEMENTS) -> list[str]:
    """Problems with the Lean library's record. An empty list means it is consistent.

    The checks are over every statement, every source file and every receipt entry,
    so a renamed declaration or an edited file is reported whichever one it is.
    """
    problems = [f"forbidden token at {where}" for where in forbidden_tokens(root)]
    receipt = read_receipt(root)
    for name, digest in receipt["files"].items():
        path = root / name
        if not path.is_file():
            problems.append(f"the receipt lists {name}, which is missing")
        elif sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"{name} has changed since the receipt was written")
    recorded = {str(path.relative_to(root)) for path in source_files(root)}
    if unrecorded := recorded - set(receipt["files"]):
        problems.append(f"the receipt does not cover {sorted(unrecorded)}")
    for name, axioms in receipt["theorems"].items():
        if extra := set(axioms) - STANDARD_AXIOMS:
            problems.append(f"{name} depends on non-standard axioms {sorted(extra)}")
    if receipt.get("forbidden_token_total") != 0 or receipt.get("build_had_warnings"):
        problems.append("the receipt records placeholder tokens or build warnings")
    if not any(
        "Build completed successfully" in line for line in receipt["lake_build_final_lines"]
    ):
        problems.append("the receipt does not record a successful build")
    wanted = pins(statements)
    if receipt["lean_toolchain"] != wanted["toolchain"]:
        problems.append("the receipt's toolchain differs from the statement map's")
    if receipt["mathlib_rev"] != wanted["mathlib_revision"]:
        problems.append("the receipt's Mathlib revision differs from the statement map's")
    declared: dict[str, set[str]] = {}
    for statement in load_statements(statements):
        path = root / statement.lean_file
        if not path.is_file():
            problems.append(f"{statement.id}: no file {statement.lean_file}")
            continue
        if statement.lean_file not in declared:
            declared[statement.lean_file] = {d.name for d in lean_declarations(path)}
        if statement.lean_declaration not in declared[statement.lean_file]:
            problems.append(f"{statement.id}: {statement.lean_declaration} is not declared")
        if statement.lean_declaration not in receipt["theorems"]:
            problems.append(f"{statement.id}: {statement.lean_declaration} is not in the receipt")
        try:
            resolve_python(statement.python)
        except Exception as error:  # noqa: BLE001 - any import failure is a reportable problem
            problems.append(f"{statement.id}: {statement.python} does not resolve ({error})")
    return problems


def grid_table(operation: str, root: Path = LEAN_ROOT) -> dict[tuple[str, str], str]:
    """Tabulate ``add`` or ``mul`` of the Lean grid arithmetic from its source.

    The Lean definition is a list of match arms tried in order, with ``_`` matching
    anything and a lower-case name that is not an element binding its argument. The
    table has the sixteen pairs of the four elements.
    """
    code = strip_comments((root / "CategoricalGnn" / "Counterexample.lean").read_text("utf-8"))
    block = re.search(rf"^def {operation} : G → G → G\n((?:\s*\|.*\n)+)", code, re.MULTILINE)
    if block is None:
        raise LeanLibraryError(f"the Lean grid has no definition of {operation}")
    arms = re.findall(r"\|\s*(\w+),\s*(\w+)\s*=>\s*(\w+)", block[1])
    table = {}
    for left in GRID_ELEMENTS:
        for right in GRID_ELEMENTS:
            for first, second, result in arms:
                bindings = {}
                matched = True
                for pattern, value in ((first, left), (second, right)):
                    if pattern in GRID_ELEMENTS:
                        matched = matched and pattern == value
                    elif pattern != "_":
                        bindings[pattern] = value
                if matched:
                    table[left, right] = bindings.get(result, result)
                    break
            else:
                raise LeanLibraryError(f"{operation} has no arm for {left}, {right}")
    return table


BOUND_EXAMPLES = LEAN_ROOT / "CategoricalGnn" / "BoundExamples.lean"
LEAN_KEYWORDS = frozenset(
    {
        "abbrev",
        "at",
        "axiom",
        "by",
        "class",
        "def",
        "deriving",
        "do",
        "else",
        "end",
        "example",
        "export",
        "extends",
        "for",
        "from",
        "fun",
        "have",
        "if",
        "import",
        "in",
        "inductive",
        "instance",
        "let",
        "local",
        "macro",
        "match",
        "mutual",
        "namespace",
        "notation",
        "open",
        "opaque",
        "private",
        "protected",
        "public",
        "section",
        "show",
        "structure",
        "syntax",
        "then",
        "theorem",
        "universe",
        "variable",
        "where",
        "with",
    }
)


def _lean_name(model: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", model)
    if not words or not words[0][0].isalpha():
        raise LeanLibraryError(f"{model!r} does not give a Lean name")
    head, *rest = (str(word) for word in words)
    name = head[0].lower() + head[1:] + "".join(w[0].upper() + w[1:] for w in rest)
    if name in LEAN_KEYWORDS:
        raise LeanLibraryError(f"{model!r} gives the Lean keyword {name}")
    return name


def _vector(values: list[str]) -> str:
    return "![" + ", ".join(values) + "]"


def bound_examples_source(descriptions: list[dict[str, Any]]) -> str:
    """The Lean file that holds the description of each bound example file.

    ``descriptions`` are the results of :func:`categorical_gnn.factorized.description`.
    For each, the file defines a ``BoundDesc``, proves by ``decide`` that every factor
    has a state, and instantiates ``BoundDesc.model_payload_iff``. The text depends only
    on the descriptions, so a test can compare it with the file in the repository and
    fail when the binding of an example changes without the Lean file.
    """
    lines = [
        "module",
        "",
        "public import CategoricalGnn.Bound",
        "",
        "/-!",
        "# The descriptions of the bound example files",
        "",
        "Written by `categorical_gnn.lean_library.bound_examples_source` from the binding of the",
        "files in `models/factorized/`.  Do not edit: run `categorical-gnn lean --write-examples`.",
        "A test compares this file with what the package writes.",
        "",
        "Each description comes with the proof that every factor has a state and with",
        "`BoundDesc.model_payload_iff` at that description: for any rational tensors in its",
        "slots, the reading in the layout is a model of the stochastic theory exactly when the",
        "tensors are lawful.  The entries of the files are not in this file.",
        "-/",
        "",
        "@[expose] public section",
        "",
        "namespace CategoricalGnn.ManySorted.Factorized.BoundExamples",
        "",
        "open CategoricalGnn.ManySorted",
    ]
    names = [_lean_name(item["file"]) for item in descriptions]
    if len(set(names)) != len(names):
        raise LeanLibraryError("two files give the same Lean name")
    for item, name in zip(descriptions, names, strict=True):
        factors, likelihoods = item["factors"], item["likelihoods"]
        if not factors or not likelihoods:
            raise LeanLibraryError(f"{item['file']}: a description needs a factor and a tensor")
        controls = ", ".join(f["control"] or "none" for f in factors)
        lines += [
            "",
            f"/-- `{item['file']}`: factors {', '.join(f['sort'] for f in factors)}; likelihoods",
            f"{', '.join(a['tensor'] for a in likelihoods)}; controls {controls}. -/",
            f"def {name} : BoundDesc where",
            f"  nF := {len(factors)}",
            f"  nM := {len(likelihoods)}",
            f"  sS := {_vector([str(f['size']) for f in factors])}",
            f"  sO := {_vector([str(a['size']) for a in likelihoods])}",
            f"  sU := {_vector([str(f['control_size']) for f in factors])}",
            "  reads := "
            + _vector([_vector([str(r).lower() for r in a["reads"]]) for a in likelihoods]),
            f"  habit := {_vector([str(f['habit']).lower() for f in factors])}",
            "",
            f"theorem {name}_pos : ∀ f, 0 < {name}.sS f := by decide",
            "",
            f"/-- The reading of `{item['file']}`: for any rational tensors in the slots of its",
            "description, the layout payload is a model of the stochastic theory exactly when the",
            "tensors are lawful. -/",
            f"theorem {name}_model_iff (t : {name}.Tensors) :",
            f"    Model t.payload.toStructure {name}.stoch ↔ t.Lawful :=",
            f"  BoundDesc.model_payload_iff {name}_pos t",
        ]
    lines += ["", "end CategoricalGnn.ManySorted.Factorized.BoundExamples", ""]
    return "\n".join(lines)


def bound_examples() -> str:
    """:func:`bound_examples_source` for the files in ``models/factorized``."""
    from . import factorized, findings

    return bound_examples_source(
        [factorized.description(factorized.load(path)) for path in findings.factorized_paths()]
    )


BOUND_CONFORMS = LEAN_ROOT / "CategoricalGnn" / "BoundConforms.lean"
_SUM_UNIV_WORD = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
}


def _frac(value: Any) -> str:
    from fractions import Fraction

    value = Fraction(value)
    if value.numerator < 0 or value.denominator <= 0:
        raise LeanLibraryError(f"{value} is not a tensor entry this generator renders")
    return (
        str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    )


def _sum_univ(size: int) -> str:
    try:
        return f"Fin.sum_univ_{_SUM_UNIV_WORD[size]}"
    except KeyError as error:
        raise LeanLibraryError(f"no Fin.sum_univ_n lemma is listed for size {size}") from error


def _value_table(bound: Any, name: str) -> dict[tuple[int, ...], Any]:
    """Every entry of a tensor, keyed by its index tuple in the tensor's own axis order."""
    from itertools import product

    from . import diagrams
    from .generative import entry as entry_of

    exact = diagrams.exact_tensors(bound.tensors)
    sizes = [bound.shape.sizes[axis] for axis in bound.shape.parameter(name).axes]
    return {index: entry_of(exact[name], index) for index in product(*(range(s) for s in sizes))}


def _match_table(fn_name: str, sizes: list[int], table: dict[tuple[int, ...], Any]) -> list[str]:
    """A Lean `def` matching every index tuple of a tensor to its rational value."""
    args = [chr(ord("i") + k) for k in range(len(sizes))]
    signature = " → ".join(f"Fin {size}" for size in sizes) + " → ℚ"
    lines = [
        f"def {fn_name} : {signature}",
        f"  | {', '.join(args)} => match {', '.join(f'{a}.val' for a in args)} with",
    ]
    for index in sorted(table):
        pattern = ", ".join(str(i) for i in index)
        lines.append(f"    | {pattern} => {_frac(table[index])}")
    lines.append(f"    | {', '.join('_' for _ in args)} => 0")
    return lines


def _has_fractions(table: dict[tuple[int, ...], Any]) -> bool:
    from fractions import Fraction

    return any(Fraction(value).denominator != 1 for value in table.values())


def _a_lemma(
    name: str, sO: int, factor_sizes: list[int], *, needs_norm_num: bool = True
) -> list[str]:
    """Lawfulness lemma for a likelihood reading one or more state factors."""
    vars_ = [f"s{k}" for k in range(len(factor_sizes))] if len(factor_sizes) > 1 else ["s"]
    binders = " ".join(f"({v} : Fin {sz})" for v, sz in zip(vars_, factor_sizes, strict=True))
    app_args = " ".join(vars_)
    cases = " <;> ".join(f"fin_cases {v}" for v in vars_)
    total = sO
    for sz in factor_sizes:
        total *= sz
    prefix = ["set_option maxHeartbeats 2000000 in"] if total > 20 else []
    sum_step = (
        f"  · {cases} <;> simp [{name}, {_sum_univ(sO)}] <;> norm_num"
        if needs_norm_num
        else f"  · {cases} <;> simp [{name}, {_sum_univ(sO)}]"
    )
    return [
        *prefix,
        f"theorem {name}_lawful {binders} :",
        f"    (∀ o : Fin {sO}, 0 ≤ {name} o {app_args}) "
        f"∧ ∑ o : Fin {sO}, {name} o {app_args} = 1 := by",
        "  refine ⟨fun o => ?_, ?_⟩",
        f"  · {cases} <;> fin_cases o <;> norm_num [{name}]",
        sum_step,
    ]


def _b_lemma(
    name: str, sS: int, sU: int, *, has_action: bool = True, needs_norm_num: bool = True
) -> list[str]:
    if not has_action:
        sum_step = (
            f"  · fin_cases p <;> simp [{name}, {_sum_univ(sS)}] <;> norm_num"
            if needs_norm_num
            else f"  · fin_cases p <;> simp [{name}, {_sum_univ(sS)}]"
        )
        return [
            f"theorem {name}_lawful (p : Fin {sS}) :",
            f"    (∀ n : Fin {sS}, 0 ≤ {name} n p) ∧ ∑ n : Fin {sS}, {name} n p = 1 := by",
            "  refine ⟨fun n => ?_, ?_⟩",
            f"  · fin_cases p <;> fin_cases n <;> norm_num [{name}]",
            sum_step,
        ]
    sum_step = (
        f"  · fin_cases p <;> fin_cases u <;> simp [{name}, {_sum_univ(sS)}] <;> norm_num"
        if needs_norm_num
        else f"  · fin_cases p <;> fin_cases u <;> simp [{name}, {_sum_univ(sS)}]"
    )
    return [
        "set_option maxHeartbeats 2000000 in",
        f"theorem {name}_lawful (p : Fin {sS}) (u : Fin {sU}) :",
        f"    (∀ n : Fin {sS}, 0 ≤ {name} n p u) ∧ ∑ n : Fin {sS}, {name} n p u = 1 := by",
        "  refine ⟨fun n => ?_, ?_⟩",
        f"  · fin_cases p <;> fin_cases u <;> fin_cases n <;> norm_num [{name}]",
        sum_step,
    ]


def _d_lemma(name: str, sS: int, *, needs_norm_num: bool = True) -> list[str]:
    sum_step = (
        f"  · simp [{name}, {_sum_univ(sS)}]; norm_num"
        if needs_norm_num
        else f"  · simp [{name}, {_sum_univ(sS)}]"
    )
    return [
        f"theorem {name}_lawful :",
        f"    (∀ s : Fin {sS}, 0 ≤ {name} s) ∧ ∑ s : Fin {sS}, {name} s = 1 := by",
        "  refine ⟨fun s => ?_, ?_⟩",
        f"  · fin_cases s <;> norm_num [{name}]",
        sum_step,
    ]


def _bound_conforms_block(
    bound: Any, doc_path: Path, lean_name: str, *, prefix: str = ""
) -> list[str]:
    """Emit the Lean declarations proving `Binds` and `FactorizedConforms` for one file.

    Supports likelihoods reading one or more state factors (ordered by the tensor's own
    axes after the outcome axis) and transition tensors with or without an action axis.
    """
    from . import factorized, gnn_document

    item = factorized.description(bound)
    factors, likelihoods = item["factors"], item["likelihoods"]
    sort_to_index = {f["sort"]: idx for idx, f in enumerate(factors)}
    witnesses: list[list[int]] = []
    for like in likelihoods:
        axis_sorts = bound.shape.parameter(like["tensor"]).axes[1:]
        read = [sort_to_index[s] for s in axis_sorts]
        if not read:
            raise LeanLibraryError(
                f"{item['file']}: {like['tensor']} reads 0 factors, cannot render conformance proof"
            )
        witnesses.append(read)

    sections = gnn_document.load_document(doc_path)
    doc_name = f"{lean_name}Doc"
    p = f"{prefix}_" if prefix else ""
    lines = [
        gnn_document.render_document(sections, doc_name),
        "",
        f"theorem {doc_name}_wellFormed : WellFormed {doc_name} := by decide",
    ]
    for m, like in enumerate(likelihoods):
        f_indices = witnesses[m]
        name = f"{p}aVal{m}"
        table = _value_table(bound, like["tensor"])
        factor_sizes = [factors[fi]["size"] for fi in f_indices]
        lines += ["", *_match_table(name, [like["size"], *factor_sizes], table)]
        lines += [
            "",
            *_a_lemma(name, like["size"], factor_sizes, needs_norm_num=_has_fractions(table)),
        ]
    for f, factor in enumerate(factors):
        name = f"{p}bVal{f}"
        table = _value_table(bound, factor["transition"])
        has_action = bool(factor["action"])
        sizes = (
            [factor["size"], factor["size"], factor["control_size"]]
            if has_action
            else [factor["size"], factor["size"]]
        )
        lines += ["", *_match_table(name, sizes, table)]
        lines += [
            "",
            *_b_lemma(
                name,
                factor["size"],
                factor["control_size"],
                has_action=has_action,
                needs_norm_num=_has_fractions(table),
            ),
        ]
        dname = f"{p}dVal{f}"
        dtable = _value_table(bound, factor["prior"])
        lines += ["", *_match_table(dname, [factor["size"]], dtable)]
        lines += ["", *_d_lemma(dname, factor["size"], needs_norm_num=_has_fractions(dtable))]
    nM, nF = len(likelihoods), len(factors)
    lines += ["", f"/-- The factors of `{lean_name}` that each likelihood reads. -/"]
    hf_names: list[list[str]] = []
    for m in range(nM):
        m_names = []
        for k, fi in enumerate(witnesses[m]):
            hname = f"{p}hfA{m}" if len(witnesses[m]) == 1 else f"{p}hfA{m}_{k}"
            lines.append(
                f"theorem {hname} : {lean_name}.reads ({m} : Fin {nM}) ({fi} : Fin {nF}) "
                "= true := by decide"
            )
            m_names.append(hname)
        hf_names.append(m_names)

    tensors_name, lawful_name = f"{lean_name}Tensors", f"{lean_name}Tensors_lawful"
    a_cases = []
    a_lawful = []
    for m in range(nM):
        x_args = " ".join(
            f"(x ⟨({fi} : Fin {nF}), {hname}⟩)"
            for fi, hname in zip(witnesses[m], hf_names[m], strict=True)
        )
        a_cases.append(f"    | ⟨{m}, _⟩, o, x => {p}aVal{m} o {x_args}")
        a_lawful.append(f"    | ⟨{m}, _⟩, x => {p}aVal{m}_lawful {x_args}")
    b_cases = [
        f"    | ⟨{f}, _⟩, n, p, u => {p}bVal{f} n p u"
        if factors[f]["action"]
        else f"    | ⟨{f}, _⟩, n, p, _ => {p}bVal{f} n p"
        for f in range(nF)
    ]
    b_lawful = [
        f"    | ⟨{f}, _⟩, p, u => {p}bVal{f}_lawful p u"
        if factors[f]["action"]
        else f"    | ⟨{f}, _⟩, p, _ => {p}bVal{f}_lawful p"
        for f in range(nF)
    ]
    d_cases = [f"    | ⟨{f}, _⟩, s => {p}dVal{f} s" for f in range(nF)]
    d_lawful = [f"    | ⟨{f}, _⟩ => {p}dVal{f}_lawful" for f in range(nF)]
    lines += [
        "",
        f"def {tensors_name} : {lean_name}.Tensors where",
        "  A := fun m o x => match m, o, x with",
        *a_cases,
        "  B := fun f n p u => match f, n, p, u with",
        *b_cases,
        "  C := fun _ _ => 0",
        "  D := fun f s => match f, s with",
        *d_cases,
        "  E := fun _ _ => 0",
        "",
        f"theorem {lawful_name} : {tensors_name}.Lawful where",
        "  A := fun m x => match m, x with",
        *a_lawful,
        "  B := fun f p u => match f, p, u with",
        *b_lawful,
        "  D := fun f => match f with",
        *d_lawful,
        "  E := fun f hf => absurd hf (by fin_cases f <;> decide)",
    ]
    naming_name = f"{lean_name}Naming"
    axes_strs = [
        "[" + ", ".join(f"({fi} : Fin {nF})" for fi in witnesses[m]) + "]" for m in range(nM)
    ]
    lines += [
        "",
        f"def {naming_name} : {lean_name}.Naming where",
        "  nameA := " + _vector([_lean_str_literal(like["tensor"]) for like in likelihoods]),
        "  nameB := " + _vector([_lean_str_literal(f["transition"]) for f in factors]),
        "  nameD := " + _vector([_lean_str_literal(f["prior"]) for f in factors]),
        "  nameE := " + _vector([_lean_str_literal(f["habit_tensor"] or "") for f in factors]),
        "  axes := " + _vector(axes_strs),
        "  action := " + _vector([str(f["action"]).lower() for f in factors]),
    ]
    binds_name = f"{lean_name}Binds"
    conforms_name = f"{lean_name}Conforms"
    lines += [
        "",
        f"theorem {binds_name} :",
        f"    BoundDesc.Binds {doc_name} {naming_name} where",
        "  axesRead := by decide",
        "  axesNodup := by decide",
        "  noAction := by decide",
        f"  positive := {lean_name}_pos",
        "  declA := by decide",
        "  declB := by decide",
        "  declD := by decide",
        "  declE := by decide",
        "  paramA := by decide",
        "  paramB := by decide",
        "  paramD := by decide",
        "  paramE := by decide",
        "  ontoA := by decide",
        "  ontoB := by decide",
        "  ontoD := by decide",
        "  ontoE := by decide",
        "",
        f"theorem {conforms_name} :",
        f"    BoundDesc.FactorizedConforms {doc_name} {naming_name} {tensors_name} :=",
        f"  {binds_name}.toConforms {doc_name}_wellFormed {lawful_name}",
    ]
    return lines


def bound_conforms_source(bound: Any, doc_path: Path, lean_name: str) -> str:
    """The Lean file that proves one bound file's `Binds` and `FactorizedConforms`."""
    from . import factorized

    item = factorized.description(bound)
    lines = [
        "module",
        "",
        "public import CategoricalGnn.FactorizedConforms",
        "public import CategoricalGnn.BoundExamples",
        "",
        "/-!",
        f"# `{item['file']}` conforms",
        "",
        "Written by `categorical_gnn.lean_library.bound_conforms_source` from the binding of",
        f"`models/factorized/{doc_path.name}`.  Do not edit: run",
        "`categorical-gnn lean --write-conforms`.  A test compares this file with what the",
        "package writes.",
        "-/",
        "",
        "@[expose] public section",
        "",
        "namespace CategoricalGnn.ManySorted.Factorized.BoundConforms",
        "",
        "open CategoricalGnn.ManySorted",
        "open FEP.GnnDocument",
        "open CategoricalGnn.ManySorted.Factorized (BoundDesc)",
        "open CategoricalGnn.ManySorted.Factorized.BoundExamples",
        "",
        *_bound_conforms_block(bound, doc_path, lean_name),
        "",
        "end CategoricalGnn.ManySorted.Factorized.BoundConforms",
        "",
    ]
    return "\n".join(lines)


def _lean_str_literal(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def bound_conforms() -> str:
    """Lean conformance proofs for every conforming well-formed file in ``models/factorized``.

    Covers both single-factor-likelihood files (``multi_agent_coordination.md``) and
    multi-factor-likelihood files (``tmaze_epistemic.md``, whose ``A_rew`` reads both
    ``s_loc`` and ``s_ctx``).
    """
    from . import factorized, findings, gnn_document

    qualifying: list[tuple[Any, Path, str]] = []
    for path in findings.factorized_paths():
        bound = factorized.load(path)
        doc = gnn_document.load_document(path)
        conf = factorized.conformance(bound)
        if gnn_document.is_well_formed(doc) and conf["holds"]:
            item = factorized.description(bound)
            qualifying.append((bound, path, _lean_name(item["file"])))
    if not qualifying:
        raise LeanLibraryError("no conforming well-formed file in models/factorized")
    names_text = ", ".join(f"`{p.stem}`" for _, p, _ in qualifying)
    lines = [
        "module",
        "",
        "public import CategoricalGnn.FactorizedConforms",
        "public import CategoricalGnn.BoundExamples",
        "",
        "/-!",
        f"# Conformance proofs for {names_text}",
        "",
        "Written by `categorical_gnn.lean_library.bound_conforms` from the bindings of the",
        "conforming well-formed files in `models/factorized/`.  Do not edit: run",
        "`categorical-gnn lean --write-conforms`.  A test compares this file with what the",
        "package writes.",
        "-/",
        "",
        "@[expose] public section",
        "",
        "namespace CategoricalGnn.ManySorted.Factorized.BoundConforms",
        "",
        "open CategoricalGnn.ManySorted",
        "open FEP.GnnDocument",
        "open CategoricalGnn.ManySorted.Factorized (BoundDesc)",
        "open CategoricalGnn.ManySorted.Factorized.BoundExamples",
    ]
    for idx, (bound, path, lean_name) in enumerate(qualifying):
        prefix = "" if idx == 0 else lean_name
        lines += ["", *_bound_conforms_block(bound, path, lean_name, prefix=prefix)]
    lines += [
        "",
        "end CategoricalGnn.ManySorted.Factorized.BoundConforms",
        "",
    ]
    return "\n".join(lines)


def _reference(label: str) -> str:
    """A manuscript cross-reference for a label, spelling out section references."""
    return f"Section [-@{label}]" if label.startswith("sec:") else f"[@{label}]"


def variables(root: Path = LEAN_ROOT) -> dict[str, str]:
    """Manuscript variables about the Lean library, after verifying its record."""
    if problems := verify(root):
        raise LeanLibraryError("the Lean library record is inconsistent: " + "; ".join(problems))
    receipt = read_receipt(root)
    statements = load_statements()
    lines = sum(len(path.read_text(encoding="utf-8").splitlines()) for path in source_files(root))
    return {
        "LEAN_TOOLCHAIN": receipt["lean_toolchain"],
        "LEAN_MATHLIB_REVISION": receipt["mathlib_rev"][:12],
        "LEAN_FILES": str(len(source_files(root)) - 1),
        "LEAN_LINES": str(lines),
        "LEAN_DECLARATIONS_AUDITED": str(len(receipt["theorems"])),
        "LEAN_STATEMENTS": str(len(statements)),
        "LEAN_STATEMENT_ROWS": "\n".join(
            f"| {_reference(s.manuscript)} | `{s.lean_declaration}` | {s.scope} |"
            for s in statements
        ),
    }
