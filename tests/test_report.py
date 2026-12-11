"""Tests for neatload.report: the plain-ASCII stderr summary."""

import re
from pathlib import Path

from neatload.models import (
    ColumnSpec,
    ColumnType,
    NearMissWarning,
    RunReport,
    TableSchema,
)
from neatload.report import render


def _report(**kwargs: object) -> RunReport:
    schema = TableSchema(
        columns=[
            ColumnSpec(
                name="cafe_owner", original_name="Café Owner", type=ColumnType.string
            ),
            ColumnSpec(name="id", original_name="id", type=ColumnType.integer),
            ColumnSpec(
                name="price",
                original_name="price",
                type=ColumnType.decimal,
                precision=9,
                scale=2,
            ),
        ]
    )
    values: dict[str, object] = {
        "input_path": Path("in.csv"),
        "output_path": Path("in.parquet"),
        "rows_read": 200,
        "rows_written": 195,
        "rows_rejected": 5,
        "schema": schema,
        "ragged_rows": 2,
        "malformed_rows": 1,
        "blank_lines": 4,
        "null_counts": {"cafe_owner": 3, "id": 0, "price": 1},
        "cleaning": {
            "cafe_owner": {"whitespace trimmed": 12, "nulls from tokens": 3},
            "price": {"currency removed": 1380, "(x) -> -x": 2},
        },
        "duration_seconds": 1.234,
    } | kwargs
    return RunReport(**values)  # type: ignore[arg-type]


def test_report_is_plain_ascii() -> None:
    text = render(_report())
    assert text.isascii()
    assert "'Caf\\xe9 Owner'" in text  # escaped, not dropped


def test_report_summary_lines() -> None:
    text = render(_report())
    assert "rows read        200" in text
    assert "rows written     195" in text
    assert "rows rejected    5 (2.50%)" in text
    assert "cast failures  2" in text
    assert "ragged rows    2" in text
    assert "bad quoting    1" in text
    assert "blank lines      4 skipped" in text
    assert "rejects          none (no rejects)" in text
    assert "time             1.23 s" in text


def test_report_columns_and_renames() -> None:
    text = render(_report())
    assert "Header renames:" in text
    assert "->  cafe_owner" in text
    assert "'id'" not in text  # unchanged names are not listed
    lines = text.splitlines()
    price = next(line for line in lines if line.strip().startswith("price "))
    assert price.split()[:3] == ["price", "decimal(9,2)", "1"]


def test_report_warnings_section() -> None:
    warning = NearMissWarning(
        column="event_date",
        almost_type=ColumnType.date,
        match_rate=0.9,
        examples=["TBD"],
    )
    text = render(_report(warnings=[warning]))
    assert "Warnings (1):" in text
    assert "event_date" in text and "90.0%" in text
    assert "Warnings" not in render(_report())


def test_report_cleanups_with_counts() -> None:
    text = render(_report())
    lines = text.splitlines()
    assert (
        "  every column: whitespace trimmed (non-breaking spaces too), null tokens -> NULL"
        in lines
    )
    price = next(line for line in lines if line.strip().startswith("price "))
    assert price.endswith("currency removed: 1,380, (x) -> -x: 2")
    owner = next(line for line in lines if line.strip().startswith("cafe_owner "))
    assert owner.endswith("whitespace trimmed: 12, nulls from tokens: 3")
    id_line = next(line for line in lines if line.strip().startswith("id "))
    assert id_line.split()[-1] == "-"  # nothing changed


def test_report_stage_times_and_temp_disk() -> None:
    text = render(
        _report(stage_seconds={"pre-pass": 2.5, "sniff": 0.25}, temp_bytes=12_345_678)
    )
    assert re.search(r"\n    pre-pass +2\.50 s\n", text)
    assert re.search(r"\n    sniff +0\.25 s\n", text)
    assert re.search(r"temp disk +12\.3 MB \(deleted\)", text)
