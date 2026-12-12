"""Command line: parse args, build NeatloadConfig, call the library, map
errors to exit codes. stdout carries only SQL; everything else is stderr."""

import os
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError

from neatload.errors import NeatloadError
from neatload.models import DateOrder, NeatloadConfig
from neatload.pipeline import to_parquet, version
from neatload.report import render

EXIT_INTERNAL_ERROR = 4

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def _stderr(text: str) -> None:
    sys.stderr.write(text.encode("ascii", "backslashreplace").decode("ascii"))
    sys.stderr.flush()


def _stdout_sql(sql: str) -> None:
    """Write raw bytes: a text-mode stdout on Windows would turn \n into \r\n, and
    `neatload x.csv > x.sql` should give exactly the .sql file neatload writes."""
    sys.stdout.flush()
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:  # e.g. an io.StringIO replacement
        sys.stdout.write(sql)
    else:
        buffer.write(sql.encode("utf-8"))
        buffer.flush()


def _fail(message: str, code: int) -> NoReturn:
    _stderr(f"neatload: error: {message}\n")
    raise typer.Exit(code)


def _debug() -> bool:
    return os.environ.get("NEATLOAD_DEBUG") == "1"


def _config_error(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        flag = "--" + "-".join(str(p) for p in e["loc"]).replace("_", "-")
        parts.append(f"{flag}: {e['msg']}")
    return "; ".join(parts)


def _print_version(value: bool) -> None:
    if value:
        sys.stdout.write(f"neatload {version()}\n")
        raise typer.Exit(0)


@app.command()
def run(
    input_path: Annotated[
        Path, typer.Argument(metavar="INPUT", help="CSV file to load.")
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Parquet file. Default: INPUT with .parquet."
        ),
    ] = None,
    sql_dialect: Annotated[str, typer.Option("--sql-dialect")] = "postgres",
    table_name: Annotated[str | None, typer.Option("--table-name")] = None,
    date_order: Annotated[DateOrder, typer.Option("--date-order")] = DateOrder.auto,
    decimal_sep: Annotated[
        str, typer.Option("--decimal-sep", help="auto, . or ,")
    ] = "auto",
    sample_rows: Annotated[int, typer.Option("--sample-rows")] = 10_000,
    batch_rows: Annotated[
        int,
        typer.Option("--batch-rows", help="Rows cleaned at a time (caps memory)."),
    ] = 25_000,
    min_match: Annotated[float, typer.Option("--min-match")] = 0.98,
    max_reject_rate: Annotated[float, typer.Option("--max-reject-rate")] = 0.01,
    rejects: Annotated[Path | None, typer.Option("--rejects")] = None,
    strict_types: Annotated[
        bool, typer.Option("--strict-types", help="Near-miss warnings exit 2.")
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", help="No report (errors still print).")
    ] = False,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace existing output files.")
    ] = False,
    report_json: Annotated[
        Path | None,
        typer.Option("--report-json", help="Also write the report as JSON."),
    ] = None,
    show_version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Print the version and exit.",
            callback=_print_version,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Clean a messy CSV into Parquet and print a CREATE TABLE statement."""
    try:
        config = NeatloadConfig(
            input_path=input_path,
            output=output,
            sql_dialect=sql_dialect,  # type: ignore[arg-type]  # pydantic validates it
            table_name=table_name,
            date_order=date_order,
            decimal_sep=decimal_sep,  # type: ignore[arg-type]
            sample_rows=sample_rows,
            batch_rows=batch_rows,
            min_match=min_match,
            max_reject_rate=max_reject_rate,
            rejects=rejects,
            strict_types=strict_types,
            quiet=quiet,
            overwrite=overwrite,
            report_json=report_json,
        )
    except ValidationError as err:
        _fail(_config_error(err), 2)

    try:
        result = to_parquet(config)
    except NeatloadError as err:
        if _debug():
            raise
        _fail(str(err), err.exit_code)
    except Exception as err:
        if _debug():
            raise
        _fail(
            f"unexpected {type(err).__name__}: {err}. This is a bug in neatload; rerun with "
            "NEATLOAD_DEBUG=1 to see the traceback.",
            EXIT_INTERNAL_ERROR,
        )

    _stdout_sql(result.sql)
    if not quiet:
        _stderr(render(result.report))
    raise typer.Exit(result.exit_code)


def main() -> None:
    app()
