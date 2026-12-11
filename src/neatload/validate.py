"""Cast every column, split good rows from rejects, and gather good-row stats.

A value fails when its cleaned text is non-null and its typed value is null
(a strict=False cast turned it into NULL). A row with any failed value is
rejected whole. Ragged and malformed-quoting records from the pre-pass go to
the same rejects file, so there's one place to look.

Everything stays lazy. run_validation executes the rejects sink, the stats
and (optionally) a good-rows sink together with pl.collect_all, so Polars
reads and cleans the data once for all of them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from neatload.clean import cleanup_exprs, text_expr, typed_expr
from neatload.io import LINE_COL, RECORD_COL, PrepassResult
from neatload.models import ColumnType, TableSchema

REJECT_COLUMNS = ["_record_number", "_line_number", "_reasons", "_raw"]
REASON_SEPARATOR = " | "
_HAS_STATS = {
    ColumnType.integer,
    ColumnType.decimal,
    ColumnType.date,
    ColumnType.timestamp,
}


@dataclass(frozen=True)
class Validation:
    """The lazy plans. Nothing has run yet."""

    good: pl.LazyFrame  # typed schema columns only, original row order
    rejects: pl.LazyFrame  # REJECT_COLUMNS, sorted by _record_number
    stats: pl.LazyFrame  # one row of good-row stats
    cleanup_labels: dict[str, list[str]]  # column -> labels, in stats column order


@dataclass(frozen=True)
class ColumnStats:
    null_count: int
    min: Any = None  # numeric, date and timestamp columns only
    max: Any = None
    cleanups: dict[str, int] = field(
        default_factory=dict
    )  # only those that changed values


@dataclass(frozen=True)
class ValidationRun:
    rows_good: int
    columns: dict[str, ColumnStats]


def _csv_field(value: pl.Expr) -> pl.Expr:
    """Quote a field the way the csv module does (only when it has to)."""
    quoted = pl.lit('"') + value.str.replace_all('"', '""', literal=True) + pl.lit('"')
    return pl.when(value.str.contains(r'[",\r\n]')).then(quoted).otherwise(value)


def validate(
    prep: PrepassResult, schema: TableSchema, null_tokens: Iterable[str]
) -> Validation:
    """Build the plans. Decimal columns must already be resolved from the full
    file (clean.resolve_decimal_types), or the cast could round."""
    tokens = list(null_tokens)
    columns = schema.columns
    text = [f"__text_{i}" for i in range(len(columns))]
    typed = [f"__typed_{i}" for i in range(len(columns))]
    failed = [f"__failed_{i}" for i in range(len(columns))]

    staged = (
        prep.scan()
        .with_columns(
            text_expr(c, tokens).alias(text[i]) for i, c in enumerate(columns)
        )
        .with_columns(
            typed_expr(c, pl.col(text[i])).alias(typed[i])
            for i, c in enumerate(columns)
        )
        .with_columns(
            (pl.col(text[i]).is_not_null() & pl.col(typed[i]).is_null()).alias(
                failed[i]
            )
            for i in range(len(columns))
        )
        .with_columns(pl.any_horizontal(pl.lit(False), *failed).alias("__any_failed"))
    )

    good_staged = staged.filter(~pl.col("__any_failed"))
    good = good_staged.select(
        pl.col(typed[i]).alias(c.name) for i, c in enumerate(columns)
    )

    reasons = [
        pl.when(pl.col(failed[i])).then(
            pl.lit(f"{c.name}: '")
            + pl.col(text[i])
            + pl.lit(f"' is not a valid {c.type.value}")
        )
        for i, c in enumerate(columns)
    ]
    cast_rejects = staged.filter(pl.col("__any_failed")).select(
        pl.col(RECORD_COL).alias("_record_number"),
        pl.col(LINE_COL).alias("_line_number"),
        pl.concat_str(reasons, separator=REASON_SEPARATOR, ignore_nulls=True).alias(
            "_reasons"
        ),
        # The original raw strings, re-serialized as one CSV record.
        pl.concat_str(
            [_csv_field(pl.col(c.name)) for c in columns], separator=","
        ).alias("_raw"),
    )
    ragged = pl.scan_csv(
        prep.ragged_path,
        schema={
            "record": pl.UInt64,
            "line": pl.UInt64,
            "expected_fields": pl.String,
            "actual_fields": pl.String,
            "reason": pl.String,
            "raw": pl.String,
        },
        empty_string_is_null=False,
    ).select(
        pl.col("record").alias("_record_number"),
        pl.col("line").alias("_line_number"),
        pl.col("reason").alias("_reasons"),
        pl.col("raw").alias("_raw"),
    )
    rejects = pl.concat([cast_rejects, ragged]).sort("_record_number")

    labels: dict[str, list[str]] = {}
    cleanup_sums: list[pl.Expr] = []
    for i, c in enumerate(columns):
        flags = cleanup_exprs(c, pl.col(c.name), pl.col(text[i]), pl.col(typed[i]))
        labels[c.name] = [label for label, _ in flags]
        cleanup_sums += [
            flag.sum().alias(f"{c.name}__cleanup_{j}")
            for j, (_, flag) in enumerate(flags)
        ]
    # Stats run on the good rows before the final select, so the raw and
    # cleaned text are still there for the cleanup counts.
    stats = good_staged.select(
        pl.len().alias("__rows"),
        *(
            pl.col(typed[i]).null_count().alias(f"{c.name}__nulls")
            for i, c in enumerate(columns)
        ),
        *(
            pl.col(typed[i]).min().alias(f"{c.name}__min")
            for i, c in enumerate(columns)
            if c.type in _HAS_STATS
        ),
        *(
            pl.col(typed[i]).max().alias(f"{c.name}__max")
            for i, c in enumerate(columns)
            if c.type in _HAS_STATS
        ),
        *cleanup_sums,
    )
    return Validation(good=good, rejects=rejects, stats=stats, cleanup_labels=labels)


def run_validation(
    validation: Validation,
    *,
    rejects_path: Path,
    good_sink: Callable[[pl.LazyFrame], pl.LazyFrame] | None = None,
) -> ValidationRun:
    """Write the rejects file, compute stats, and run good_sink (e.g. a lazy
    sink_parquet from write.py) in one pass over the data."""
    plans = [
        validation.stats,
        validation.rejects.sink_csv(rejects_path, lazy=True),
    ]
    if good_sink is not None:
        plans.append(good_sink(validation.good))
    stats_df = pl.collect_all(plans)[0]
    row = stats_df.row(0, named=True)
    names = [
        c.removesuffix("__nulls") for c in stats_df.columns if c.endswith("__nulls")
    ]
    return ValidationRun(
        rows_good=row["__rows"],
        columns={
            name: ColumnStats(
                null_count=row[f"{name}__nulls"],
                min=row.get(f"{name}__min"),
                max=row.get(f"{name}__max"),
                cleanups={
                    label: count
                    for j, label in enumerate(validation.cleanup_labels[name])
                    if (count := row[f"{name}__cleanup_{j}"])
                },
            )
            for name in names
        },
    )
