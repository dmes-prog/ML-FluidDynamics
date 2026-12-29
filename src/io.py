"""Reading measurement data from delimited text files."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

__all__ = ["load_csv", "save_csv"]

_COMMENT_PREFIXES = ("#", "%")


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _split(line: str, delimiter: str | None) -> list[str]:
    return [c.strip() for c in (line.split(delimiter) if delimiter else line.split())]


def load_csv(path, xcol: int = 0, ucol: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Read ``(x, u)`` from a delimited text file.

    Parameters
    ----------
    xcol, ucol : zero-based column indices of the position and the velocity.

    The delimiter (comma, semicolon, tab or whitespace) is detected
    automatically, lines starting with ``#`` or ``%`` are ignored and an
    optional header row is skipped. This accepts typical CSV exports as well
    as the whitespace-separated tables published with DNS/experimental data
    sets.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith(_COMMENT_PREFIXES)]
    if not lines:
        raise ValueError(f"{path}: no data rows found")

    first = lines[0]
    delimiter = next((d for d in (",", ";", "\t") if d in first), None)
    rows = [_split(ln, delimiter) for ln in lines]

    def cells(row):
        return row[xcol], row[ucol]

    try:
        if not all(_is_number(c) for c in cells(rows[0])):
            rows = rows[1:]  # header row
        if not rows:
            raise ValueError("no data rows")
        data = np.array([[float(c) for c in cells(r)] for r in rows])
    except (ValueError, IndexError) as exc:
        raise ValueError(
            f"{path}: expected two numeric columns (position, velocity) at indices {xcol} and {ucol}"
        ) from exc
    return data[:, 0], data[:, 1]


def save_csv(path, x, u, header=("y", "u")) -> None:
    """Write measurements as a two-column CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(zip(map(float, x), map(float, u)))
