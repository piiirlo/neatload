"""The human-readable run summary (stderr). Plain ASCII only: Windows
consoles can choke on fancy symbols, and data values can be anything."""

from __future__ import annotations

from neatload.clean import ALWAYS_APPLIED
from neatload.models import ColumnSpec, ColumnType, DateOrder, RunReport


def _ascii(text: str) -> str:
    return text.encode("ascii", "backslashreplace").decode("ascii")


def _type_label(col: ColumnSpec) -> str:
    if col.type is ColumnType.decimal:
        return f"decimal({col.precision},{col.scale})"
    if col.type is ColumnType.date and col.date_order in (DateOrder.mdy, DateOrder.dmy):
        return f"date ({col.date_order.value})"
    if col.type is ColumnType.timestamp:
        return "timestamp (UTC)" if col.timezone_aware else "timestamp"
    if col.semantic_type:
        return f"string/{col.semantic_type}"
    return col.type.value


def _table(rows: list[list[str]], indent: str = "  ") -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return [
        indent
        + "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]


def render(report: RunReport) -> str:
    """The full report as one string, ending with a newline."""
    pct = f"{report.reject_rate:.2%}"
    summary = [
        ["input", str(report.input_path)],
        ["encoding", report.encoding],
        ["rows read", f"{report.rows_read:,}"],
        ["rows written", f"{report.rows_written:,}"],
        ["rows rejected", f"{report.rows_rejected:,} ({pct})"],
        ["  cast failures", f"{report.cast_failures:,}"],
        ["  ragged rows", f"{report.ragged_rows:,}"],
        ["  bad quoting", f"{report.malformed_rows:,}"],
        ["blank lines", f"{report.blank_lines:,} skipped"],
        ["parquet", str(report.output_path)],
        [
            "rejects",
            str(report.rejects_path) if report.rejects_path else "none (no rejects)",
        ],
        ["sql", str(report.ddl_path) if report.ddl_path else "-"],
        ["table", report.table_name or "-"],
        ["time", f"{report.duration_seconds:.2f} s"],
        *([["  " + k, f"{v:.2f} s"] for k, v in report.stage_seconds.items()]),
        ["temp disk", f"{report.temp_bytes / 1e6:,.1f} MB (deleted)"],
    ]
    lines = ["neatload report", *_table(summary)]

    renames = [(o, c) for o, c in report.schema_.header_map() if o != c]
    if renames:
        lines += ["", "Header renames:"]
        lines += _table([[repr(o), "->", c] for o, c in renames])

    lines += ["", "Columns:", f"  every column: {ALWAYS_APPLIED}"]
    rows = [["column", "type", "nulls", "values changed"]]
    for col in report.schema_.columns:
        nulls = report.null_counts.get(col.name)
        rows.append(
            [
                col.name,
                _type_label(col),
                "-" if nulls is None else f"{nulls:,}",
                ", ".join(
                    f"{k}: {v:,}" for k, v in report.cleaning.get(col.name, {}).items()
                )
                or "-",
            ]
        )
    lines += _table(rows)

    if report.warnings:
        lines += ["", f"Warnings ({len(report.warnings)}):"]
        lines += [f"  - {w.message}" for w in report.warnings]
    return _ascii("\n".join(lines)) + "\n"
