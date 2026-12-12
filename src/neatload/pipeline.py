"""One run, start to finish: the library call behind the CLI.

pre-pass -> sniff -> full-file decimal sizes -> validate + write (one pass)
-> DDL -> report. All outputs land atomically at the end.
"""

from __future__ import annotations

import importlib.metadata
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from neatload.clean import resolve_decimal_types
from neatload.ddl import DdlContext, get_dialect, render_sql
from neatload.errors import AmbiguityError, ConfigError
from neatload.io import prepass
from neatload.models import NeatloadConfig, RunReport, TableSchema
from neatload.sniff import sniff
from neatload.validate import ValidationRun, run_validation
from neatload.write import AtomicOutputs, check_outputs


class NearMissError(AmbiguityError):
    """--strict-types and at least one near-miss warning. Exit 2."""


@dataclass(frozen=True)
class RunResult:
    report: RunReport
    sql: str  # the .sql file's content, also what the CLI prints to stdout
    exit_code: int


def version() -> str:
    try:
        return importlib.metadata.version("neatload")
    except importlib.metadata.PackageNotFoundError:  # running from a source tree
        return "0+unknown"


def _check_paths(config: NeatloadConfig) -> None:
    outputs = [p.resolve() for p in config.output_paths]
    if config.input_path.resolve() in outputs:
        raise ConfigError(
            f"An output path is the input file {config.input_path}. Choose another --output."
        )
    if len(set(outputs)) != len(outputs):
        raise ConfigError(
            "Two outputs point to the same file: "
            + ", ".join(str(p) for p in config.output_paths)
            + ". Choose different --output / --rejects / --report-json paths."
        )
    check_outputs(config.output_paths, overwrite=config.overwrite)


def _with_nullability(schema: TableSchema, run: ValidationRun) -> TableSchema:
    """NOT NULL when the loaded data has no nulls in a column and at least one row."""
    return TableSchema(
        columns=[
            c.model_copy(
                update={
                    "nullable": not (
                        run.rows_good > 0 and run.columns[c.name].null_count == 0
                    )
                }
            )
            for c in schema.columns
        ]
    )


def to_parquet(config: NeatloadConfig) -> RunResult:
    """Run neatload. Raises NeatloadError subclasses, each with its exit code."""
    started = time.perf_counter()
    generated_at = datetime.now(UTC)
    dialect = get_dialect(config.sql_dialect)
    _check_paths(config)

    stages: dict[str, float] = {}
    mark = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal mark
        now = time.perf_counter()
        stages[stage] = now - mark
        mark = now

    with (
        prepass(config.input_path, sample_rows=config.sample_rows) as prep,
        AtomicOutputs() as out,
    ):
        lap("pre-pass")
        sniffed = sniff(prep.header, prep.sample, config)
        lap("sniff")
        if config.strict_types and sniffed.warnings:
            raise NearMissError(
                "--strict-types: stopping before writing anything.\n"
                + "\n".join(f"  - {w.message}" for w in sniffed.warnings)
            )
        schema = resolve_decimal_types(
            prep.batches(config.batch_rows), sniffed.schema, config.null_tokens
        )
        lap("decimal pass")

        parquet_tmp = out.temp_for(config.output_path)
        rejects_tmp = out.temp_for(config.rejects_path)
        run = run_validation(
            prep,
            schema,
            config.null_tokens,
            rejects_path=rejects_tmp,
            parquet_path=parquet_tmp,
            batch_rows=config.batch_rows,
        )
        lap("validate+write")
        rows_rejected = prep.total_records - run.rows_good
        if rows_rejected == 0:
            out.discard(config.rejects_path)

        schema = _with_nullability(schema, run)
        table = config.resolved_table_name
        ctx = DdlContext(
            source_name=config.input_path.name,
            generated_at=generated_at,
            neatload_version=version(),
            row_count=run.rows_good,
            parquet_name=config.output_path.name,
        )
        sql = render_sql(dialect, schema, table, ctx)
        out.write_text(config.ddl_path, sql)

        report = RunReport(
            input_path=config.input_path,
            output_path=config.output_path,
            rows_read=prep.total_records,
            rows_written=run.rows_good,
            rows_rejected=rows_rejected,
            schema=schema,
            cleaning={name: s.cleanups for name, s in run.columns.items()},
            warnings=sniffed.warnings,
            ragged_rows=prep.ragged_count - prep.malformed_count,
            malformed_rows=prep.malformed_count,
            blank_lines=prep.blank_lines,
            encoding=prep.encoding,
            null_counts={name: s.null_count for name, s in run.columns.items()},
            rejects_path=config.rejects_path if rows_rejected else None,
            ddl_path=config.ddl_path,
            table_name=table,
            neatload_version=ctx.neatload_version,
            generated_at=generated_at,
            duration_seconds=time.perf_counter() - started,
            stage_seconds=stages,
            temp_bytes=prep.read_path.stat().st_size + prep.ragged_path.stat().st_size,
        )
        if config.report_json:
            out.write_text(
                config.report_json, report.model_dump_json(indent=2, by_alias=True)
            )
        out.commit()

    # A rejects file from an earlier run would now be stale. It can only exist
    # here if --overwrite was passed (check_outputs refused otherwise).
    if rows_rejected == 0:
        config.rejects_path.unlink(missing_ok=True)

    code = report.exit_code(
        max_reject_rate=config.max_reject_rate, strict_types=config.strict_types
    )
    return RunResult(report=report, sql=sql, exit_code=code)
