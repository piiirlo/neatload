"""Read raw fixture values for unit tests (plain csv module, no neatload)."""

import csv
import io

from tests.fixtures.make_fixtures import DATA_DIR, ENCODINGS


def read_rows(name: str) -> list[list[str]]:
    """All rows of a fixture, header included, decoded with its real encoding."""
    text = (DATA_DIR / name).read_bytes().decode(ENCODINGS.get(name, "utf-8"))
    return list(csv.reader(io.StringIO(text, newline="")))


def read_column(name: str, column: str) -> list[str]:
    """Raw values of one column, found by its raw header."""
    header, *rows = read_rows(name)
    idx = header.index(column)
    return [row[idx] for row in rows if len(row) == len(header)]
