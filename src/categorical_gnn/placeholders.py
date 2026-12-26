"""Canonical manuscript placeholder syntax shared by the ledger, gate and renderer.

A placeholder is ``{{NAME}}``, where ``NAME`` is ``UPPER_SNAKE_CASE`` with no whitespace
inside the braces. Every component that reads manuscript sources uses these rules so that
the build gate, the ledger and the renderer accept and reject the same text.
"""

from __future__ import annotations

import re

TOKEN_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
PLACEHOLDER = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")
_COMPLETE = re.compile(r"\{\{([^{}]*)\}\}")
_STRAY_OPEN = re.compile(r"\{\{")
_STRAY_CLOSE = re.compile(r"(?<![A-Za-z0-9_])\}\}|(?<![A-Za-z0-9_])[A-Z][A-Z0-9_]*\}\}")


def tokens(text: str) -> list[str]:
    """The distinct canonical placeholder names in ``text``, sorted."""
    return sorted(set(PLACEHOLDER.findall(text)))


def syntax_problems(text: str) -> list[str]:
    """Malformed placeholders and unmatched ``{{`` or ``}}`` delimiters in ``text``.

    Complete double-braced candidates that are not canonical placeholders are malformed.
    Remaining double braces outside a complete candidate are unmatched delimiters. A
    closing ``}}`` is flagged only after an upper-case token or outside a LaTeX brace chain
    (preceded by a non-word character), so ordinary ``\\mathrm{...}}`` closes stay prose.
    """
    problems: list[str] = []
    masked = list(text)
    for match in _COMPLETE.finditer(text):
        if not PLACEHOLDER.fullmatch(match.group(0)):
            problems.append(f"malformed variable {match.group(0)}")
        else:
            if match.start() > 0 and text[match.start() - 1] == "{":
                problems.append("unmatched delimiter {{")
            if match.end() < len(text) and text[match.end()] == "}":
                problems.append("unmatched delimiter }}")
        for index in range(match.start(), match.end()):
            masked[index] = " "
    remainder = "".join(masked)
    if _STRAY_OPEN.search(remainder):
        problems.append("unmatched delimiter {{")
    for match in _STRAY_CLOSE.finditer(remainder):
        problems.append(f"unmatched delimiter {match.group(0)}")
    return [problem for problem in dict.fromkeys(problems) if problem]
