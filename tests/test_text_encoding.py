"""Guard against mis-decoded text (UTF-8 read as Latin-1) reaching a page, a brief or the site.

A pound sign written through the wrong encoding becomes "Â£", and a dash becomes "â€“". Both
render without error, so only a scan like this catches them before a client does.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ("app", "src", "site", "docs", "README.md")
SUFFIXES = {".py", ".md", ".html", ".js", ".css", ".toml", ".json"}
MOJIBAKE = ("\u00c2\u00a3", "\u00e2\u20ac", "\u00c3\u00a9")


def _files() -> list[Path]:
    files: list[Path] = []
    for name in SCANNED:
        path = ROOT / name
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.suffix in SUFFIXES and p.is_file())
    return files


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_mis_decoded_text(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    found = [token for token in MOJIBAKE if token in text]
    assert not found, f"{path.relative_to(ROOT)} contains mis-decoded text: {found}"
