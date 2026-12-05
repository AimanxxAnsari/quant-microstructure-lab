"""Write generated results into the README between marker comments.

A study renders a Markdown block; ``inject_file`` replaces whatever sits between
``<!-- NAME:START -->`` and ``<!-- NAME:END -->``. Text outside the markers is never touched.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from quant_micro.errors import InvalidParameterError


def markers(name: str) -> tuple[str, str]:
    return f"<!-- {name}:START -->", f"<!-- {name}:END -->"


def inject(text: str, name: str, block: str) -> str:
    start, end = markers(name)
    if text.count(start) != 1 or text.count(end) != 1:
        raise InvalidParameterError(f"expected exactly one {start} and one {end}")
    head, rest = text.split(start)
    _, tail = rest.split(end)
    return f"{head}{start}\n{block.strip()}\n{end}{tail}"


def inject_file(path: Path, name: str, block: str) -> None:
    path.write_text(inject(path.read_text(), name, block))


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A Markdown table from already formatted cells (pipes escaped)."""

    def esc(c: str) -> str:
        return c.replace("|", "\\|")

    lines = ["| " + " | ".join(esc(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)
