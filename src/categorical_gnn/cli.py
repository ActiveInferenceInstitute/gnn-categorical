"""Command line interface. All logic lives in the modules it calls.

Expected failures (an unreadable file, an unknown model, a malformed ledger) print one
line to standard error and return exit code 2. A failed enumeration check or a typed
numeral returns 1. A model that fails the stochastic theory is a reported result and
never changes the exit code.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from . import (
    attestation,
    composition,
    factorized,
    findings,
    gnn_canonical,
    gnn_export,
    gnn_io,
    gnn_tying,
    lean_library,
    pretty,
    tying,
)
from .analysis import (
    ARITHMETICS,
    analyze_model,
    build_ledger,
    check_arithmetic,
    check_exit_code,
    enumeration_checks,
    format_analysis,
    format_check,
    model_paths,
    write_slow_checks,
)
from .arithmetic import decimal_rationals, float64
from .generative import GenerativeTheories, ShapeError, dimensions, shape_of
from .ledger import (
    HydrationError,
    LedgerError,
    manuscript_variables,
    read_ledger,
    scan_literals,
    write_ledger,
)

PROGRAM = "categorical-gnn"
LEVELS = ("architecture", "stochastic", "fixed", "tied")
ARITHMETIC_CHOICES = {"rationals": decimal_rationals, "float64": float64}
EXPECTED_ERRORS = (
    attestation.AttestationError,
    composition.CompositionError,
    gnn_io.GnnError,
    gnn_export.ExportError,
    lean_library.LeanLibraryError,
    ShapeError,
    factorized.FactorizedError,
    tying.TyingError,
    LedgerError,
    HydrationError,
    OSError,
    UnicodeDecodeError,
)


class CliError(ValueError):
    """The command line itself is wrong."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CliError(message)


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog=PROGRAM, description="Generative models in GNN as coherent theories.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    models = commands.add_parser("models", help="list the repository models")
    models.add_argument("--models-dir", metavar="DIR", help="default: the repository models")
    analyze = commands.add_parser("analyze", help="analyze models and print a report")
    analyze.add_argument("targets", nargs="*", metavar="NAME|PATH", help="default: all models")
    analyze.add_argument("--models-dir", metavar="DIR", help="default: the repository models")
    analyze.add_argument("--json", action="store_true", help="print JSON instead of text")
    compose = commands.add_parser("compose-likelihoods", help="check a finite GNN likelihood chain")
    compose.add_argument("manifest", type=Path, help="gnn-categorical-chain/v1 JSON file")
    check = commands.add_parser(
        "check", help="run the enumeration checks and the fixed-theory check"
    )
    check.add_argument(
        "--slow",
        action="store_true",
        help="also run and persist the opt-in slow tier (some seconds, not a few)",
    )
    ledger = commands.add_parser("ledger", help="write the results ledger")
    ledger.add_argument("--output", required=True, metavar="PATH")
    ledger.add_argument("--models-dir", metavar="DIR", help="default: the repository models")
    variables = commands.add_parser("variables", help="print the manuscript variables as JSON")
    variables.add_argument("--ledger", metavar="PATH", help="default: compute a fresh ledger")
    scan = commands.add_parser("scan", help="find numerals typed into markdown files")
    scan.add_argument("paths", nargs="+", metavar="PATH")
    scan.add_argument("--allow", action="append", default=[], metavar="LITERAL")
    theory = commands.add_parser("theory", help="print a theory of a model")
    theory.add_argument("target", metavar="NAME|PATH")
    theory.add_argument("--level", choices=LEVELS, default="stochastic")
    theory.add_argument("--arithmetic", choices=sorted(ARITHMETIC_CHOICES), default="rationals")
    theory.add_argument("--format", choices=("text", "markdown", "json"), default="text")
    theory.add_argument("--limit", type=int, default=3, metavar="N", help="sequents per family")
    export = commands.add_parser("export", help="write a model back as a GNN file")
    export.add_argument("target", metavar="NAME|PATH")
    export.add_argument("--output", required=True, metavar="PATH")
    canonical = commands.add_parser("canonical", help="compare with GNN's canonical reading")
    canonical.add_argument("targets", nargs="*", metavar="NAME|PATH", help="default: all models")
    canonical.add_argument("--models-dir", metavar="DIR", help="default: the repository models")
    lean = commands.add_parser("lean", help="check the record of the Lean library")
    lean.add_argument(
        "--write-examples",
        nargs="?",
        const=str(lean_library.BOUND_EXAMPLES),
        metavar="PATH",
        help="write lean/CategoricalGnn/BoundExamples.lean, or PATH, from the binding of the "
        "examples",
    )
    lean.add_argument(
        "--write-conforms",
        nargs="?",
        const=str(lean_library.BOUND_CONFORMS),
        metavar="PATH",
        help="write lean/CategoricalGnn/BoundConforms.lean, or PATH, proving the first "
        "models/factorized file whose likelihoods each read one state factor conforms",
    )
    lean.add_argument(
        "--write-receipt",
        metavar="BUILD_LOG",
        help="regenerate lean/build-receipt.json from audit-output.txt and this captured "
        "'lake build' log, after a real build and 'lake env lean Audit.lean > "
        "audit-output.txt'",
    )
    factored = commands.add_parser(
        "factorized", help="check models with several state factors and modalities"
    )
    factored.add_argument("targets", nargs="*", metavar="PATH", help="default: models/factorized")
    factored.add_argument("--json", action="store_true", help="print JSON instead of text")
    attest = commands.add_parser(
        "attest", help="write or verify a local qualification attestation record"
    )
    attest.add_argument("--output", metavar="PATH", help="write attestation JSON to PATH")
    attest.add_argument("--verify", metavar="PATH", help="verify an attestation JSON at PATH")
    attest.add_argument(
        "--gate-exit-code",
        type=int,
        metavar="CODE",
        help="exit code of the gate run being attested (required with --output)",
    )
    attest.add_argument(
        "--gate-log",
        metavar="PATH",
        help="captured gate log to digest (--output) or verify (--verify)",
    )
    attest.add_argument(
        "--lean-build-log",
        metavar="PATH",
        help="fresh lake build log to digest (--output) or verify (--verify)",
    )
    attest.add_argument(
        "--lean-audit-output",
        metavar="PATH",
        help="fresh Audit.lean output to compare (--output) or verify (--verify)",
    )
    attest.add_argument(
        "--ledger",
        metavar="PATH",
        help="build ledger JSON to digest (--output) or verify (--verify)",
    )
    attest.add_argument(
        "--render-report",
        metavar="PATH",
        help="render.json report to digest (--output) or verify (--verify)",
    )
    attest.add_argument("--tests", type=int, metavar="N", help="number of passing tests")
    attest.add_argument(
        "--coverage", type=float, metavar="PCT", help="measured branch coverage percentage"
    )
    attest.add_argument("--tier", choices=("standard", "slow"), default="standard")
    return parser


def _resolve_model_paths(models_dir: str | None = None) -> list[Path]:
    directory = Path(models_dir) if models_dir else gnn_io.default_models_dir()
    if not directory.is_dir():
        raise gnn_io.GnnError(
            f"no model corpus directory at {directory}; the installed wheel ships Apache-2.0 "
            "code and its data. Pass an explicit GNN "
            f"file path, --models-dir DIR, or set {gnn_io.MODELS_ENV}"
        )
    paths = model_paths(directory)
    if not paths:
        raise gnn_io.GnnError(f"no GNN model files in {directory}")
    return paths


def _load_all(targets: Sequence[str], models_dir: str | None = None) -> list[gnn_io.GnnModel]:
    if targets:
        if models_dir:
            directory = Path(models_dir)
            resolved = [
                directory / f"{t}.md" if not Path(t).suffix and not Path(t).exists() else Path(t)
                for t in targets
            ]
            return [gnn_io.load(p) for p in resolved]
        return [gnn_io.load(t) for t in targets]
    return [gnn_io.load(p) for p in _resolve_model_paths(models_dir)]


def _models(args: argparse.Namespace) -> int:
    for path in _resolve_model_paths(getattr(args, "models_dir", None)):
        model = gnn_io.load(path)
        print(f"{path.stem}\t{model.name}\t{model.section}")
    return 0


def _analyze(args: argparse.Namespace) -> int:
    analyses = [
        analyze_model(m) for m in _load_all(args.targets, getattr(args, "models_dir", None))
    ]
    if args.json:
        print(json.dumps([a.to_dict() for a in analyses], indent=2, sort_keys=True))
    else:
        print("\n\n".join(format_analysis(a) for a in analyses))
    return 0


def _compose(args: argparse.Namespace) -> int:
    report = composition.check_manifest(args.manifest)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


def _check(args: argparse.Namespace) -> int:
    checks = enumeration_checks()
    if args.slow:
        checks = checks + write_slow_checks()
    for check in checks:
        print(format_check(check))
    fixing_failures = 0
    for model in _load_all(()):
        for key, make in ARITHMETICS:
            result = check_arithmetic(key, make(), model)
            sound = result.architecture_model and result.fixing_holds
            fixing_failures += not sound
            print(
                f"{'PASS' if sound else 'FAIL'} fixed theory {model.path.stem} / {result.name}: "
                f"architecture model {result.architecture_model}, fixing sequents "
                f"{result.fixing_holds}; stochastic theory "
                f"{'holds' if result.stochastic_model else 'fails (reported, not an error)'}"
            )
    code = check_exit_code(checks, fixing_failures)
    passed = sum(c.passed for c in checks)
    print(f"{passed} of {len(checks)} enumeration checks passed; {fixing_failures} fixing failures")
    return code


def _ledger(args: argparse.Namespace) -> int:
    models_dir = Path(args.models_dir) if args.models_dir else None
    built = build_ledger(models_dir)
    target = write_ledger(built, args.output)
    totals = built["totals"]
    print(
        f"wrote {target}: {totals['models']} models, {totals['factorized_models']} factorized "
        f"models, {totals['enumeration_checks']} "
        f"enumeration checks ({totals['enumeration_passed']} passed)"
    )
    return 0


def _variables(args: argparse.Namespace) -> int:
    ledger: Any = read_ledger(args.ledger) if args.ledger else build_ledger()
    print(json.dumps(manuscript_variables(ledger), indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def _scan(args: argparse.Namespace) -> int:
    total = 0
    for name in args.paths:
        try:
            text = Path(name).read_text(encoding="utf-8")
        except OSError as error:
            raise OSError(f"cannot read {name}: {error.strerror or error}") from error
        for line, literal in scan_literals(text, args.allow):
            print(f"{name}:{line}: {literal}")
            total += 1
    print(f"{total} typed numerals in {len(args.paths)} files")
    return 1 if total else 0


def _read(target: str) -> tuple[Any, dict[str, Any], str | None]:
    """The shape, tensors and tying text of a model in either layout."""
    path = Path(target)
    if path.is_file() and any("_" in name for name in gnn_io.load_factorized(path).tensors):
        bound = factorized.load(path)
        return bound.shape, bound.tensors, bound.source.tying
    model = gnn_io.load(target)
    return shape_of(model.tensors), model.tensors, model.tying


def _theory(args: argparse.Namespace) -> int:
    shape, tensors, declared = _read(args.target)
    theories = GenerativeTheories(shape, ARITHMETIC_CHOICES[args.arithmetic]())
    chosen = {
        "architecture": lambda: theories.architecture,
        "stochastic": lambda: theories.stochastic,
        "fixed": lambda: theories.fixed(tensors),
        "tied": lambda: gnn_tying.model_theory(theories, declared),
    }[args.level]()
    if args.format == "json":
        print(gnn_export.theory_json(chosen))
    elif args.format == "markdown":
        print(pretty.theory_markdown(chosen, limit_per_family=args.limit))
    else:
        print(f"{chosen.name}: {len(chosen.sequents)} sequents")
        for family in pretty.theory_listing(chosen, limit_per_family=args.limit):
            print(f"  {family.family} ({family.total})")
            for line in family.rendered:
                print(f"    {line}")
    return 0


def _export_factorized(source: Path, output: str) -> int:
    bound = factorized.load(source)
    text = gnn_export.to_gnn_factorized(
        bound.source.name, bound.shape, bound.tensors, bound.roles, tying=bound.source.tying
    )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    verdict = gnn_canonical.validate_gnn_file(path)
    back = factorized.load(path)
    same = (back.shape, back.roles, back.tensors) == (bound.shape, bound.roles, bound.tensors)
    declared = _declarations(back.source.tying) == _declarations(bound.source.tying)
    print(
        f"wrote {path}: GNN validation {'passed' if verdict.valid else 'FAILED'}; "
        f"shape and tensors read back {'equal' if same else 'DIFFERENT'}"
        + (
            ""
            if bound.source.tying is None
            else f"; ties and fixes {'equal' if declared else 'DIFFERENT'}"
        )
    )
    if bound.source.other_parameters:
        print(
            "not written, because they are not tensors of the model: "
            + ", ".join(bound.source.other_parameters)
        )
    return 0 if verdict.valid and same and declared else 1


def _export(args: argparse.Namespace) -> int:
    source = Path(args.target)
    if source.is_file() and any("_" in name for name in gnn_io.load_factorized(source).tensors):
        return _export_factorized(source, args.output)
    model = gnn_io.load(args.target)
    tensors = model.tensors
    transition = tensors.get("B")
    transition_order = gnn_export.B_ORDER
    before = None
    if transition is not None and len(dimensions(transition)) == 3:
        before = gnn_canonical.canonical_report(model)
        if before.b_source_order is not None:
            tensors = {
                **tensors,
                "B": gnn_canonical.reorder_b(transition, before.b_source_order),
            }
        elif before.declared_b_order:
            transition_order = before.declared_b_order
    path = gnn_export.write_gnn(
        args.output, model.name, tensors, tying=model.tying, b_order=transition_order
    )
    verdict = gnn_canonical.validate_gnn_file(path)
    back = gnn_io.load(path)
    same = back.tensors == tensors
    if before is not None:
        after = gnn_canonical.canonical_report(back)
        same = same and before.canonical_tensors.get("B") == after.canonical_tensors.get("B")
    declared = _declarations(back.tying) == _declarations(model.tying)
    print(
        f"wrote {path}: GNN validation {'passed' if verdict.valid else 'FAILED'}; "
        f"tensors read back {'equal' if same else 'DIFFERENT'}"
        + (
            ""
            if model.tying is None
            else f"; ties and fixes {'equal' if declared else 'DIFFERENT'}"
        )
    )
    return 0 if verdict.valid and same and declared else 1


def _declarations(text: str | None) -> gnn_tying.Declarations:
    return gnn_tying.Declarations() if text is None else gnn_tying.parse(text)


def _canonical(args: argparse.Namespace) -> int:
    for model in _load_all(args.targets, getattr(args, "models_dir", None)):
        report = gnn_canonical.canonical_report(model)
        print(f"{model.path.stem}: builder {report.builder_error or 'ran'}")
        for name, tensor in report.tensors.items():
            print(
                f"  {name}: largest change {tensor.max_change}; "
                f"unit as authored {tensor.authored_unit}; unit after GNN {tensor.canonical_unit}"
            )
    return 0


def _lean(args: argparse.Namespace) -> int:
    if args.write_examples:
        Path(args.write_examples).write_text(lean_library.bound_examples(), encoding="utf-8")
        print(f"wrote {args.write_examples}")
        return 0
    if args.write_conforms:
        Path(args.write_conforms).write_text(lean_library.bound_conforms(), encoding="utf-8")
        print(f"wrote {args.write_conforms}")
        return 0
    if args.write_receipt:
        lean_library.write_receipt(Path(args.write_receipt))
        print(f"wrote {lean_library.LEAN_ROOT / 'build-receipt.json'}")
        return 0
    problems = lean_library.verify()
    for problem in problems:
        print(problem)
    statements = lean_library.load_statements()
    print(f"{len(statements)} statements mapped; {len(problems)} problems")
    return 1 if problems else 0


def _factorized(args: argparse.Namespace) -> int:
    paths = [Path(t) for t in args.targets] or findings.factorized_paths()
    records = [factorized.record(path) for path in paths]
    if args.json:
        print(json.dumps(records, indent=2, sort_keys=True))
        return 0
    for item in records:
        print("\n".join(factorized.report_lines(item)))
    return 0


def _attest(args: argparse.Namespace) -> int:
    if args.verify:
        data = json.loads(Path(args.verify).read_text(encoding="utf-8"))
        problems = attestation.verify_attestation(
            data,
            gate_log=Path(args.gate_log) if args.gate_log else None,
            lean_build_log=Path(args.lean_build_log) if args.lean_build_log else None,
            lean_audit_output=Path(args.lean_audit_output) if args.lean_audit_output else None,
            ledger_path=Path(args.ledger) if args.ledger else None,
            render_report_path=Path(args.render_report) if args.render_report else None,
        )
        for problem in problems:
            print(problem)
        print(f"attestation verified: {len(problems)} problems")
        return 1 if problems else 0
    if not args.output:
        raise CliError("attest requires --output PATH or --verify PATH")
    if args.gate_exit_code is None:
        raise CliError("attest --output requires --gate-exit-code CODE")
    record = attestation.build_attestation(
        gate_exit_code=args.gate_exit_code,
        gate_tier=args.tier,
        gate_log=Path(args.gate_log) if args.gate_log else None,
        tests_passed=args.tests,
        coverage_percent=args.coverage,
        lean_build_log=Path(args.lean_build_log) if args.lean_build_log else None,
        lean_audit_output=Path(args.lean_audit_output) if args.lean_audit_output else None,
        ledger_path=Path(args.ledger) if args.ledger else None,
        render_report_path=Path(args.render_report) if args.render_report else None,
    )
    written = attestation.write_attestation(record, args.output)
    verified = record["lean"]["fast_gate_receipt_verified"]
    print(f"wrote {written}: commit {record['git']['commit'][:12]}, lean verified {verified}")
    return 0


HANDLERS = {
    "models": _models,
    "analyze": _analyze,
    "compose-likelihoods": _compose,
    "check": _check,
    "ledger": _ledger,
    "variables": _variables,
    "scan": _scan,
    "theory": _theory,
    "export": _export,
    "canonical": _canonical,
    "lean": _lean,
    "factorized": _factorized,
    "attest": _attest,
}


def main(argv: list[str] | None = None) -> int:
    """Run the command line. Returns the exit code instead of exiting."""
    try:
        args = _build_parser().parse_args(argv)
        return HANDLERS[args.command](args)
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 0
    except (CliError, *EXPECTED_ERRORS) as error:
        print(f"{PROGRAM}: error: {error}", file=sys.stderr)
        return 2
