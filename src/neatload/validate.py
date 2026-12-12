"""Cast every column, split good rows from rejects, and gather good-row stats.

A value fails when its cleaned text is non-null and its typed value is null
(a strict=False cast turned it into NULL). A row with any failed value is
rejected whole. Ragged and malformed-quoting records from the pre-pass go to
the same rejects file, so there's one place to look.

run_validation works batch by batch (prep.batches: at most batch_rows rows
of the pre-pass copy at a time), so memory is capped by the batch size, not
the file size. For each batch the stats, the rejects and the good rows come
out of one pl.collect_all, so each batch is cleaned once. Good rows are
appended to one Parquet file, rejects to one CSV (the batch's cast failures
merged with the ragged records whose record numbers fall in the batch, so the
file stays sorted by _record_number), and stats and cleanup counts are
summed across batches.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import polars as pl

from neatload.clean import cleanup_exprs, text_expr, typed_expr
from neatload.io import LINE_COL, RECORD_COL, PrepassResult
from neatload.models import ColumnType, TableSchema
from neatload.write import sink_batches

REJECT_COLUMNS = ["_record_number", "_line_number", "_reasons", "_raw"]
DEFAULT_BATCH_ROWS = 25_000
REASON_SEPARATOR = " | "
_HAS_STATS = {
    ColumnType.integer,
    ColumnType.decimal,
    ColumnType.date,
    ColumnType.timestamp,
}


@dataclass(frozen=True)
class Validation:
    """The lazy plans for one batch. Nothing has run yet."""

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


def _plans(
    source: pl.LazyFrame,
    ragged: pl.LazyFrame,
    schema: TableSchema,
    null_tokens: Iterable[str],
) -> Validation:
    """Build the plans for source (good records, as prep.scan() gives them)
    and ragged (rejects from the pre-pass for the same record range)."""
    tokens = list(null_tokens)
    columns = schema.columns
    text = [f"__text_{i}" for i in range(len(columns))]
    typed = [f"__typed_{i}" for i in range(len(columns))]
    failed = [f"__failed_{i}" for i in range(len(columns))]

    staged = (
        source.with_columns(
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
    prep: PrepassResult,
    schema: TableSchema,
    null_tokens: Iterable[str],
    *,
    rejects_path: Path,
    parquet_path: Path | None = None,
    batch_rows: int = DEFAULT_BATCH_ROWS,
) -> ValidationRun:
    """Clean and validate every good record, batch by batch: write the rejects
    file (always, header included), write good rows to parquet_path if given,
    and return the good-row stats. Decimal columns must already be resolved
    from the full file (clean.resolve_decimal_types), or the cast could round.

    The batches are a Python generator that Polars' streaming sink_parquet
    pulls from (write.sink_batches), so the good rows go straight to the
    Parquet file in one pass and memory stays bounded by the batch size."""
    tokens = list(null_tokens)
    good_schema = pl.Schema(
        _plans(prep.scan(), prep.scan_ragged(), schema, tokens).good.collect_schema()
    )
    totals = _Totals()
    with rejects_path.open("wb") as rejects_out:
        batches = _good_batches(prep, schema, tokens, batch_rows, rejects_out, totals)
        if parquet_path is None:
            for _ in batches:
                pass
        else:
            sink_batches(batches, good_schema, parquet_path)
    return totals.result(schema)


def _good_batches(
    prep: PrepassResult,
    schema: TableSchema,
    tokens: list[str],
    batch_rows: int,
    rejects_out: BinaryIO,
    totals: _Totals,
) -> Iterator[pl.DataFrame]:
    """Validate batch by batch. Rejects are appended to rejects_out (merged
    with the ragged records in each batch's record range, so the file stays
    sorted), stats are added to totals, and the good rows are yielded."""
    ragged = prep.scan_ragged()
    done = 0  # highest record number handled so far
    header = True
    for batch in prep.batches(batch_rows):
        last = batch[RECORD_COL][-1]
        in_range = pl.col("_record_number").is_between(done, last, closed="right")
        plans = _plans(batch.lazy(), ragged.filter(in_range), schema, tokens)
        stats, rejects, good = pl.collect_all([plans.stats, plans.rejects, plans.good])
        rejects.write_csv(rejects_out, include_header=header)
        totals.add(stats.row(0, named=True), plans.cleanup_labels)
        header, done = False, last
        yield good
    tail = ragged.filter(pl.col("_record_number") > done).collect()
    tail.write_csv(rejects_out, include_header=header)


@dataclass
class _Totals:
    """Good-row stats summed (or min/max-ed) across batches."""

    rows: int = 0
    nulls: dict[str, int] = field(default_factory=dict)
    mins: dict[str, Any] = field(default_factory=dict)
    maxes: dict[str, Any] = field(default_factory=dict)
    cleanups: dict[str, dict[str, int]] = field(default_factory=dict)

    def add(self, row: dict[str, Any], labels: dict[str, list[str]]) -> None:
        self.rows += row["__rows"]
        for name, column_labels in labels.items():
            self.nulls[name] = self.nulls.get(name, 0) + row[f"{name}__nulls"]
            low, high = row.get(f"{name}__min"), row.get(f"{name}__max")
            if low is not None:
                current = self.mins.get(name)
                self.mins[name] = low if current is None else min(current, low)
            if high is not None:
                current = self.maxes.get(name)
                self.maxes[name] = high if current is None else max(current, high)
            counts = self.cleanups.setdefault(name, {})
            for j, label in enumerate(column_labels):
                counts[label] = counts.get(label, 0) + (
                    row[f"{name}__cleanup_{j}"] or 0
                )

    def result(self, schema: TableSchema) -> ValidationRun:
        return ValidationRun(
            rows_good=self.rows,
            columns={
                c.name: ColumnStats(
                    null_count=self.nulls.get(c.name, 0),
                    min=self.mins.get(c.name),
                    max=self.maxes.get(c.name),
                    cleanups={
                        label: count
                        for label, count in self.cleanups.get(c.name, {}).items()
                        if count
                    },
                )
                for c in schema.columns
            },
        )
