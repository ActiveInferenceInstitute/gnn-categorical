"""Check public navigation against Git, independently of the manuscript renderer."""

import posixpath
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = MarkdownIt().enable("table")


class GuideLinks(HTMLParser):
    """Read links and images after Markdown has resolved references and escaped examples."""

    def __init__(self, page: Path, text: str):
        super().__init__()
        self.page = page
        self.targets: set[Path] = set()
        self.feed(MARKDOWN.render(text))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag not in {"a", "img"}:
            return
        url = urlsplit(dict(attrs).get("href" if tag == "a" else "src") or "")
        if url.path and not url.scheme and not url.netloc:
            path = self.page.parent / unquote(url.path)
            self.targets.add(Path(posixpath.normpath(path)))


def broken_links(links, tracked):
    # A directory is public only if Git has a file below it.
    members = tracked | {parent for path in tracked for parent in path.parents}
    return {(page, target) for page, target in links if target not in members}


def test_public_guide_links_resolve_in_git():
    if not (ROOT / ".git").exists():
        pytest.skip("the source distribution has no Git index")
    raw = subprocess.check_output(["git", "ls-files", "--cached", "-z"], cwd=ROOT)
    tracked = {Path(name.decode()) for name in raw.split(b"\0") if name}
    links = set()
    for page in sorted(tracked):
        if page.suffix != ".md":
            continue
        # Manuscript sections use the staged layout. GNN model files are data.
        if page.parent == Path("docs/manuscript") and (
            page.match("atlas_*.md") or page.match("[0-9][0-9]_*.md") or page.name == "preamble.md"
        ):
            continue
        if page.is_relative_to("models") and page.name not in {"README.md", "AGENTS.md"}:
            continue
        source = ROOT / page
        assert source.resolve() == source, page
        targets = GuideLinks(page, source.read_text(encoding="utf-8")).targets
        links.update((page, target) for target in targets)

    # Keep the reader's entry points even if a guide or its last link disappears.
    distribution = (Path("README.md"), Path("docs/distribution.md"))
    assert {
        distribution,
        (Path("docs/README.md"), Path("docs/manuscript")),
        (Path("docs/manuscript/README.md"), Path("docs/visual-abstracts.md")),
    } <= links
    assert not broken_links(links, tracked)
    for _, target in links:
        path = ROOT / target
        assert path.resolve() == path, target
        assert path.is_file() if target in tracked else path.is_dir(), target

    # The target still exists on disk, just as a generated file would after a build.
    assert distribution in broken_links(links, tracked - {distribution[1]})


def test_guide_link_syntax():
    text = """[guide][ref] ![diagram](<../plot (draft).png>) [remote](https://example.org/)
    `[example](output/ignored)` [section](#here)

[ref]: ./notes%20and%20examples.md#details

~~~
[example](output/ignored)
~~~
"""
    links = GuideLinks(Path("docs/README.md"), text)
    assert links.targets == {Path("docs/notes and examples.md"), Path("plot (draft).png")}
