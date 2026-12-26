"""Render the manuscript to PDF and HTML with the pinned docxology/template renderer.

The build step writes a bundle that holds ``manuscript-variables.json`` and
``figures/``. This script copies the manuscript sources into a temporary workspace,
replaces every ``{{TOKEN}}`` with its value from the bundle, checks cross-references
and citations, and calls the template's renderer. It runs in two processes: the
first validates the template checkout, the second runs inside the template's own
environment where ``infrastructure`` can be imported.
"""

import json
import os
import re
import shutil
import subprocess
from argparse import SUPPRESS, ArgumentParser
from dataclasses import replace
from hashlib import sha256
from html.parser import HTMLParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from urllib.parse import unquote, urlsplit

TEMPLATE_REVISION = "c8f4a979978f103d7ab4631b6fc8a38dee36a34f"
PROJECT = "categorical-gnn"
MANUSCRIPT = Path(__file__).resolve().parents[1] / "docs" / "manuscript"


def _placeholder_rules() -> ModuleType:
    source = Path(__file__).resolve().parents[1] / "src" / "categorical_gnn" / "placeholders.py"
    spec = spec_from_file_location("_manuscript_placeholders", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the manuscript placeholder rules from {source}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PLACEHOLDERS = _placeholder_rules()
TOKEN = PLACEHOLDERS.PLACEHOLDER
CROSSREF = r"(?:sec|eq|fig|tbl|def|prop|thm|lem|cor|rem|axiom|claim|ex):[a-z][a-z0-9_]*"
DISPLAY_END = re.compile(r"\$\$\s+\{#(eq:[a-z][a-z0-9_]*)\}")
FIGURE = re.compile(r"\]\(\.\./figures/([^)\s]+\.png)\)")


class Page(HTMLParser):
    """Collect the identifiers, links and images a browser would see."""

    def __init__(self, source: Path):
        super().__init__()
        self.identifiers: set[str] = set()
        self.links: list[str] = []
        self.images: set[str] = set()
        self.linked_images: set[str] = set()
        self._anchor: str | None = None
        self.resources: set[str] = set()
        self.feed(source.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if identifier := attrs.get("id"):
            self.identifiers.add(identifier)
        if reference := attrs.get("href"):
            self.links.append(reference)
        if tag == "a":
            self._anchor = attrs.get("href")
        if tag in {"script", "img", "source"} and attrs.get("src"):
            self.resources.add(attrs["src"])
        if tag == "link" and attrs.get("href"):
            self.resources.add(attrs["href"])
        if tag == "img":
            source = attrs.get("src", "")
            if not source or not (attrs.get("alt") or "").strip():
                raise ValueError("an HTML image lacks a source or a text alternative")
            self.images.add(source)
            if source == self._anchor:
                self.linked_images.add(source)

    def handle_endtag(self, tag):
        if tag == "a":
            self._anchor = None


def figure_pages(inputs: list[Path]) -> dict[str, set[str]]:
    """Collect authored figures for the pinned renderer's flat sections and index."""
    pages = {}
    for path in inputs:
        section = f"{path.parent.name}__{path.stem}.html"
        pages[section] = set(FIGURE.findall(path.read_text(encoding="utf-8")))
    pages["index.html"] = set().union(*pages.values())
    if not pages["index.html"]:
        raise ValueError("the manuscript has no figure links")
    return pages


def hydrate(text: str, variables: dict[str, str], name: str) -> tuple[str, list[str]]:
    """Replace every canonical token, refusing malformed, unknown and empty ones."""
    if problems := PLACEHOLDERS.syntax_problems(text):
        raise ValueError(f"malformed manuscript placeholders in {name}: {'; '.join(problems)}")
    keys = sorted(set(TOKEN.findall(text)))
    missing = [key for key in keys if not variables.get(key, "").strip()]
    if missing:
        raise ValueError(f"unresolved manuscript variables in {name}: {', '.join(missing)}")
    return TOKEN.sub(lambda match: variables[match[1]], text), keys


def cross_reference_labels(inputs: list[Path], bibliography: Path) -> set[str]:
    """Check labels, references, equation numbering and citation keys before rendering."""
    sections = [path.read_text(encoding="utf-8") for path in inputs]
    text = "\n".join(sections)
    labels = re.findall(rf"\{{[^}}\n]*?#({CROSSREF})(?=[\s}}])", text)
    if len(labels) != len(set(labels)):
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        raise ValueError(f"duplicate cross-reference labels: {', '.join(duplicates)}")
    refs = {ref.lower() for ref in re.findall(rf"@({CROSSREF})\b", text, flags=re.IGNORECASE)}
    if missing := refs - set(labels):
        raise ValueError(f"unknown manuscript references: {', '.join(sorted(missing))}")
    equations = []
    for path, section in zip(inputs, sections, strict=True):
        opened = False
        for line in section.splitlines():
            if not line.startswith("$$"):
                continue
            if not opened and line.strip() == "$$":
                opened = True
            elif opened and (end := DISPLAY_END.fullmatch(line.strip())):
                equations.append(end[1])
                opened = False
            else:
                raise ValueError(f"every displayed equation needs a closing label in {path.name}")
        if opened:
            raise ValueError(f"unclosed display equation in {path.name}")
    if set(equations) != {key for key in labels if key.startswith("eq:")}:
        raise ValueError("every equation label must belong to a numbered display")
    keys = re.findall(
        r"^\s*@\w+\s*\{\s*([^,\s]+)\s*,", bibliography.read_text(encoding="utf-8"), re.MULTILINE
    )
    if len(keys) != len({key.casefold() for key in keys}):
        raise ValueError("the bibliography contains duplicate keys")
    citations = {
        cite
        for cite in re.findall(r"(?<![\w./])@([a-zA-Z][a-zA-Z0-9:_-]*)", text)
        if not re.fullmatch(CROSSREF, cite, flags=re.IGNORECASE)
    }
    if missing := citations - set(keys):
        raise ValueError(f"unknown citations: {', '.join(sorted(missing))}")
    if unused := set(keys) - citations:
        raise ValueError(f"uncited bibliography entries: {', '.join(sorted(unused))}")
    return set(labels)


def validate_web(web_dir: Path, labels: set[str], figures: set[str]) -> None:
    """Check the combined HTML page for targets, images and leftover tokens."""
    index = web_dir / "index.html"
    page = Page(index)
    if missing := labels - page.identifiers:
        raise ValueError(f"missing HTML cross-reference targets: {', '.join(sorted(missing))}")
    if missing := figures - page.images:
        raise ValueError(f"figures missing from the HTML: {', '.join(sorted(missing))}")
    if TOKEN.search(index.read_text(encoding="utf-8")):
        raise ValueError("an unresolved manuscript variable reached the HTML")


def resolve_mathjax_paths(html: str) -> str:
    """Resolve page-relative offline font components before MathJax applies its loader base."""

    def resolve_config(match: re.Match[str]) -> str:
        return re.sub(
            r'(\b(?:mathjax|fontURL|dynamicPrefix): )("assets/mathjax-[^"]+")',
            r"\1new URL(\2, document.baseURI).href",
            match[0],
        )

    return re.sub(
        r"<script data-template-mathjax-config>.*?</script>", resolve_config, html, flags=re.DOTALL
    )


def validate_offline_page(html: Path, bundle: Path, figures: set[str], emitted: set[Path]) -> None:
    """Resolve local links and resources against this edition's delivered files."""
    bundle = bundle.resolve()
    page = Page(html)
    for link in sorted(page.resources | set(page.links)):
        uri = urlsplit(link)
        if uri.scheme == "data":
            continue
        resource = link in page.resources
        if not resource:
            if uri.scheme in {"https", "http", "mailto"}:
                continue
            if not (uri.scheme or uri.netloc or uri.path):
                fragment = unquote(uri.fragment)
                if html.name == "index.html" and fragment and fragment not in page.identifiers:
                    raise ValueError(f"broken section link in the HTML: {link}")
                continue
        decoded = unquote(uri.path)
        relative = Path(os.path.normpath(Path("web") / decoded))
        path = (html.parent / decoded).resolve()
        if (
            uri.scheme
            or uri.netloc
            or relative not in emitted
            or not path.is_relative_to(bundle)
            or not path.is_file()
        ):
            kind = "offline resource" if resource else "relative link"
            raise ValueError(f"unavailable {kind} in {html.name}: {link}")
    for name in sorted(figures):
        link = f"../figures/{name}"
        if link not in page.linked_images:
            raise ValueError(f"missing linked figure in {html.name}: {name}")
        if (html.parent / link).resolve() != bundle / "figures" / name:
            raise ValueError(f"redirected figure in {html.name}: {name}")


def copy_web_bundle(
    source: Path,
    bundle: Path,
    labels: set[str],
    pages: dict[str, set[str]],
    cover: str | None = None,
) -> list[Path]:
    """Copy the renderer's HTML and nested assets and qualify the delivered files."""
    web = bundle / "web"
    web.mkdir(exist_ok=True)
    notice = Path("web/RENDERED-ASSET-NOTICES.txt")
    shutil.copyfile(MANUSCRIPT / notice.name, bundle / notice)
    emitted = [notice]
    for item in sorted(source.rglob("*")):
        relative = item.relative_to(source)
        if item.is_file() and (
            relative.parts[0] == "assets"
            or len(relative.parts) == 1
            and item.suffix in {".html", ".ico", ".css", ".js"}
        ):
            target = web / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.suffix == ".html":
                target.write_text(
                    resolve_mathjax_paths(item.read_text(encoding="utf-8")), encoding="utf-8"
                )
            else:
                shutil.copy2(item, target)
            emitted.append(target.relative_to(bundle))
    figures = pages["index.html"].copy()
    web_figures = {f"../figures/{name}" for name in figures}
    if cover:
        asset = Path("web/assets/paper-cover.png")
        generated = bundle / "figures" / cover
        if asset not in emitted or (bundle / asset).read_bytes() != generated.read_bytes():
            raise ValueError("the offline cover differs from the generated cover")
        figures.add(cover)
        web_figures.add("assets/paper-cover.png")
    emitted.extend(Path("figures") / name for name in sorted(figures))
    members = set(emitted)
    if missing := {Path("web") / name for name in pages} - members:
        raise ValueError(f"missing rendered pages: {sorted(missing)}")
    for path in emitted:
        if path.parent == Path("web") and path.suffix == ".html":
            validate_offline_page(bundle / path, bundle, pages.get(path.name, set()), members)
    validate_web(web, labels, web_figures)
    return emitted


def template_python() -> tuple[Path, Path]:
    """Locate the prepared template checkout and confirm its revision and cleanliness."""
    configured = os.environ.get("TEMPLATE_ROOT")
    if not configured:
        raise ValueError("set TEMPLATE_ROOT to the prepared, pinned docxology/template checkout")
    root = Path(configured)
    if not root.is_absolute():
        raise ValueError("TEMPLATE_ROOT must be an absolute path")
    root = root.resolve(strict=True)
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}

    def git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(root), *arguments],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return result.stdout.strip()

    if git("rev-parse", "--verify", "HEAD") != TEMPLATE_REVISION:
        raise ValueError(f"docxology/template must be checked out at {TEMPLATE_REVISION}")
    if git("status", "--porcelain", "--", "infrastructure", "pyproject.toml", "uv.lock"):
        raise ValueError("the pinned template renderer has local changes")
    interpreter = root / ".venv" / "bin" / "python"
    if not interpreter.is_file():
        raise ValueError("prepare the renderer environment with uv sync --locked in TEMPLATE_ROOT")
    return root, interpreter


def render_native(bundle: Path, work: Path) -> None:
    """Hydrate, check and render inside the template's environment."""
    import yaml
    from infrastructure.rendering import RenderingConfig, RenderManager
    from pypdf import PdfReader

    variables = json.loads((bundle / "manuscript-variables.json").read_text(encoding="utf-8"))
    source, output = work / "manuscript", work / "output"
    shutil.copytree(MANUSCRIPT, source, ignore=shutil.ignore_patterns("AGENTS.md", "README.md"))
    figures = output / "figures"
    shutil.copytree(bundle / "figures", figures)
    inputs = sorted(source.glob("atlas_*.md")) + sorted(source.glob("[0-9][0-9]_*.md"))
    settings = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
    used: dict[str, list[str]] = {}
    for path in [*inputs, source / "preamble.md"]:
        text, keys = hydrate(path.read_text(encoding="utf-8"), variables, path.name)
        path.write_text(text, encoding="utf-8")
        if keys:
            used[path.name] = keys
    labels = cross_reference_labels(inputs, source / "references.bib")
    page_figures = figure_pages(inputs)
    cover = Path(settings["paper"]["cover"]["image"]).name
    cited = page_figures["index.html"] | {cover}
    if missing := cited - {path.name for path in figures.glob("*.png")}:
        raise ValueError(f"the manuscript cites figures the build did not make: {sorted(missing)}")
    config = replace(
        RenderingConfig.from_project_config(settings),
        manuscript_dir=str(source),
        output_dir=str(output),
        figures_dir=str(figures),
        pdf_dir=str(output / "pdf"),
        web_dir=str(output / "web"),
    )
    manager = RenderManager(config, manuscript_dir=source, figures_dir=figures)
    pdf_path = manager.render_combined_pdf(inputs, source, project_name=PROJECT)
    web_path = manager.render_combined_web(inputs, source, project_name=PROJECT)
    pdf = PdfReader(pdf_path, strict=True)
    opening = [cover]
    for name in settings["paper"]["frontmatter"]:
        page_source = (source / name).read_text(encoding="utf-8")
        opening.extend(FIGURE.findall(page_source))
    rgb = Path("opening-rgb.json")
    expected = json.loads((bundle / rgb).read_text(encoding="utf-8"))
    if len(opening) != 5 or len(set(opening)) != 5 or set(expected) != set(opening):
        raise ValueError("expected a cover and four distinct graphical abstracts")
    for number, name in enumerate(opening):
        images = pdf.pages[number].images
        if len(images) != 1 or images[0].image is None:
            raise ValueError(f"expected one opening image on page {number + 1}")
        rendered = images[0].image.convert("RGB")
        if sha256(rendered.tobytes()).hexdigest() != expected[name]:
            raise ValueError(f"unexpected opening image on page {number + 1}")
    pages = [page.extract_text() for page in pdf.pages]
    if any(TOKEN.search(text) for text in pages):
        raise ValueError("an unresolved manuscript variable reached the PDF")
    if sum(len(page.images) for page in pdf.pages) < len(cited):
        raise ValueError("the PDF does not contain every cited figure")
    log = (pdf_path.parent / "_combined_manuscript.log").read_text(
        encoding="utf-8", errors="replace"
    )
    if re.search(r"Warning: (?:(?:Reference|Citation) .* undefined|There were undefined)", log):
        raise ValueError("the final LaTeX pass reported an unresolved reference or citation")
    (bundle / "pdf").mkdir(exist_ok=True)
    final_pdf = Path("pdf") / f"{PROJECT}.pdf"
    shutil.copy2(pdf_path, bundle / final_pdf)
    pdf_notice = Path("pdf/RENDERED-ASSET-NOTICES.txt")
    shutil.copyfile(MANUSCRIPT / pdf_notice.name, bundle / pdf_notice)
    web_files = copy_web_bundle(web_path.parent, bundle, labels, page_figures, cover)
    outputs = [rgb, final_pdf, pdf_notice, *web_files]
    report = {
        "renderer": "https://github.com/docxology/template",
        "revision": TEMPLATE_REVISION,
        "manuscript_inputs_sha256": {
            path.name: sha256((MANUSCRIPT / path.name).read_bytes()).hexdigest()
            for path in [
                *inputs,
                source / "config.yaml",
                source / "preamble.md",
                source / "references.bib",
                source / pdf_notice.name,
            ]
        },
        "manuscript_variables_sha256": sha256(
            (bundle / "manuscript-variables.json").read_bytes()
        ).hexdigest(),
        "manuscript_variable_keys": used,
        "numbered_elements": sorted(labels),
        "figures": sorted(cited),
        "opening_images": opening,
        "pdf_pages": len(pdf.pages),
        "files": {p.as_posix(): sha256((bundle / p).read_bytes()).hexdigest() for p in outputs},
    }
    (bundle / "render.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, required=True, help="absolute path to the build bundle"
    )
    parser.add_argument("--native-work", type=Path, help=SUPPRESS)
    args = parser.parse_args()
    if not args.bundle.is_absolute():
        parser.error("--bundle must be an absolute path")
    bundle = args.bundle.resolve(strict=True)
    for required in ("manuscript-variables.json", "figures"):
        if not (bundle / required).exists():
            parser.error(f"the bundle has no {required}")
    if args.native_work:
        render_native(bundle, args.native_work)
        return 0
    if not shutil.which("pandoc-crossref"):
        parser.error("pandoc-crossref is required for numbered equations, figures and tables")
    root, interpreter = template_python()
    environment = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    environment.setdefault("SOURCE_DATE_EPOCH", "1795564800")
    with TemporaryDirectory(prefix=".render-", dir=root) as work:
        result = subprocess.run(
            [
                str(interpreter),
                "-B",
                "-P",
                str(Path(__file__).resolve()),
                "--bundle",
                str(bundle),
                "--native-work",
                work,
            ],
            env=environment,
            cwd=root,
            stdin=subprocess.DEVNULL,
            timeout=900,
            check=False,
        )
    return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Manuscript render failed: {error}") from error
