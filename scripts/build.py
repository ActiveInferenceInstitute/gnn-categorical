"""Build the bundle and render the manuscript. All logic lives in ``categorical_gnn.build``."""

import json
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

from categorical_gnn.build import BuildError, build_bundle


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="bundle directory to write")
    parser.add_argument("--no-render", action="store_true", help="stop after ledger and figures")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        summary = build_bundle(output)
    except BuildError as error:
        print(f"Build failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    if args.no_render:
        return 0
    render = Path(__file__).with_name("render_manuscript.py")
    return subprocess.run(
        [sys.executable, str(render), "--bundle", str(output)], check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
