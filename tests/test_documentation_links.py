"""Check public navigation against Git, independently of the manuscript renderer."""

import posixpath
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

import pytest
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = MarkdownIt().enable("table")


class Reference(NamedTuple):
    page: Path
    target: Path
    tag: str


class GuideLinks(HTMLParser):
    """Read links and images after Markdown has resolved references and escaped examples."""

    def __init__(self, page: Path, text: str):
        super().__init__()
        self.page = page
        self.references: set[Reference] = set()
        self.feed(MARKDOWN.render(text))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag not in {"a", "img"}:
            return
        url = urlsplit(dict(attrs).get("href" if tag == "a" else "src") or "")
        if url.path and not url.scheme and not url.netloc:
            path = self.page.parent / unquote(url.path)
            self.references.add(Reference(self.page, Path(posixpath.normpath(path)), tag))


def broken_links(links, tracked):
    # A directory is public only if Git has a file below it.
    members = tracked | {parent for path in tracked for parent in path.parents}
    return {link for link in links if link.target not in (members if link.tag == "a" else tracked)}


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
        links.update(GuideLinks(page, source.read_text(encoding="utf-8")).references)

    # Keep the reader's entry points even if a guide or its last link disappears.
    distribution = Reference(Path("README.md"), Path("docs/distribution.md"), "a")
    assert {
        distribution,
        Reference(Path("docs/README.md"), Path("docs/manuscript"), "a"),
        Reference(Path("docs/manuscript/README.md"), Path("docs/visual-abstracts.md"), "a"),
    } <= links
    assert not broken_links(links, tracked)
    for target in {link.target for link in links}:
        path = ROOT / target
        assert path.resolve() == path, target
        assert path.is_file() if target in tracked else path.is_dir(), target

    # The target still exists on disk, just as a generated file would after a build.
    assert distribution in broken_links(links, tracked - {distribution.target})


def test_guide_link_syntax():
    text = """[guide][ref] ![diagram](<../plot (draft).png>) [remote](https://example.org/)
    `[example](output/ignored)` [section](#here)

[ref]: ./notes%20and%20examples.md#details

~~~
[example](output/ignored)
~~~
"""
    page = Path("docs/README.md")
    assert GuideLinks(page, text).references == {
        Reference(page, Path("docs/notes and examples.md"), "a"),
        Reference(page, Path("plot (draft).png"), "img"),
    }


def test_images_cannot_replace_navigation():
    page = Path("README.md")
    tracked = {Path("docs/distribution.md")}
    for target in (Path("docs"), Path("docs/distribution.md")):
        text = f"[guide]({target})"
        link = Reference(page, target, "a")
        assert GuideLinks(page, text).references == {link}
        assert not broken_links({link}, tracked)
        images = GuideLinks(page, "!" + text).references
        assert images == {Reference(page, target, "img")}
        assert link not in images
        assert bool(broken_links(images, tracked)) == (target == Path("docs"))
