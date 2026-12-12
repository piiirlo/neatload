"""End-to-end tests: the real CLI on the fixtures, via typer's CliRunner."""

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner, Result

import neatload.pipeline
from neatload.cli import EXIT_INTERNAL_ERROR, app
from neatload.models import RunReport
from tests.fixtures.make_fixtures import DATA_DIR

GOLDEN = Path(__file__).parent / "golden"


def _copy(name: str, tmp_path: Path) -> Path:
    """Copy a fixture into tmp_path, so outputs land there."""
    return Path(shutil.copy(DATA_DIR / name, tmp_path / name))


def _cli(*args: str | Path, env: dict[str, str] | None = None) -> Result:
    return CliRunner(env=env).invoke(app, [str(a) for a in args])


def _files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def _without_timestamp(sql: str) -> list[str]:
    return [
        line for line in sql.splitlines() if not line.startswith("-- Generated at:")
    ]


# --- Company X ------------------------------------------------------------


@pytest.fixture(scope="module")
def company_x(tmp_path_factory: pytest.TempPathFactory) -> tuple[Result, Path]:
    tmp_path = tmp_path_factory.mktemp("company_x")
    src = _copy("company_x_orders.csv", tmp_path)
    return _cli(src, "--report-json", tmp_path / "report.json"), tmp_path


def test_company_x_exit_0_and_files(company_x: tuple[Result, Path]) -> None:
    result, folder = company_x
    assert result.exit_code == 0, result.stderr
    assert _files(folder) == [
        "company_x_orders.csv",
        "company_x_orders.parquet",
        "company_x_orders.sql",
        "company_x_orders_rejects.csv",
        "report.json",
    ]


def test_company_x_parquet(company_x: tuple[Result, Path]) -> None:
    _, folder = company_x
    df = pl.read_parquet(folder / "company_x_orders.parquet")
    assert df.height == 397
    assert df.schema == pl.Schema(
        {
            "order_id": pl.Int64,
            "order_date": pl.Date,
            "customer_email": pl.String,
            "price": pl.Decimal(9, 2),
            "qty": pl.Int64,
            "zip": pl.String,
            "shipped": pl.Boolean,
        }
    )
    meta = pq.ParquetFile(folder / "company_x_orders.parquet").metadata
    column = meta.row_group(0).column(0)
    assert column.compression == "ZSTD"
    assert column.statistics is not None and column.statistics.has_min_max


def test_company_x_rejects(company_x: tuple[Result, Path]) -> None:
    _, folder = company_x
    with (folder / "company_x_orders_rejects.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    assert [r["_record_number"] for r in rows] == ["13", "17", "21"]


def test_company_x_sql_matches_golden(company_x: tuple[Result, Path]) -> None:
    _, folder = company_x
    sql = (folder / "company_x_orders.sql").read_text(encoding="utf-8")
    golden = (GOLDEN / "company_x_orders.sql").read_text(encoding="utf-8")
    assert _without_timestamp(sql) == _without_timestamp(golden)


def test_stdout_is_only_the_sql(company_x: tuple[Result, Path]) -> None:
    result, folder = company_x
    assert result.stdout == (folder / "company_x_orders.sql").read_text(
        encoding="utf-8"
    )
    for line in result.stdout.splitlines():
        assert line == "" or line.startswith(("--", "CREATE TABLE", "    ", ");")), line
    assert "rows read" not in result.stdout


def test_report_goes_to_stderr(company_x: tuple[Result, Path]) -> None:
    result, _ = company_x
    assert re.search(r"rows rejected +3 \(0\.75%\)", result.stderr)
    assert result.stderr.isascii()


def test_report_json(company_x: tuple[Result, Path]) -> None:
    _, folder = company_x
    text = (folder / "report.json").read_text(encoding="utf-8")
    report = RunReport.model_validate_json(text)
    assert (report.rows_read, report.rows_written, report.rows_rejected) == (
        400,
        397,
        3,
    )
    assert json.loads(text)["schema"]["columns"][0]["name"] == "order_id"


# --- exit codes -----------------------------------------------------------


def test_ambiguous_dates_exit_2_then_0_with_flag(tmp_path: Path) -> None:
    src = _copy("dates_ambiguous.csv", tmp_path)
    result = _cli(src)
    assert result.exit_code == 2
    assert "--date-order mdy" in result.stderr and result.stdout == ""
    assert _files(tmp_path) == ["dates_ambiguous.csv"]  # nothing written
    result = _cli(src, "--date-order", "mdy")
    assert result.exit_code == 0, result.stderr
    df = pl.read_parquet(tmp_path / "dates_ambiguous.parquet")
    assert df["order_date"].dt.month().to_list()[:2] == [
        1,
        3,
    ]  # 01/02, 03/04: month first


def test_ragged_rows_exit_1_and_files_still_written(tmp_path: Path) -> None:
    src = _copy("ragged_rows.csv", tmp_path)
    result = _cli(src)
    assert result.exit_code == 1
    assert {"ragged_rows.parquet", "ragged_rows_rejects.csv", "ragged_rows.sql"} <= set(
        _files(tmp_path)
    )
    assert pl.read_parquet(tmp_path / "ragged_rows.parquet").height == 6
    assert re.search(r"ragged rows +2\n", result.stderr)
    assert result.stdout.startswith("-- Generated by neatload")


def test_near_miss_warns_then_strict_exits_2(tmp_path: Path) -> None:
    src = _copy("near_miss.csv", tmp_path)
    result = _cli(src)
    assert result.exit_code == 0, result.stderr
    assert "Warnings (1):" in result.stderr and "event_date" in result.stderr

    strict_dir = tmp_path / "strict"
    strict_dir.mkdir()
    src = _copy("near_miss.csv", strict_dir)
    result = _cli(src, "--strict-types")
    assert result.exit_code == 2
    assert "--strict-types" in result.stderr and "event_date" in result.stderr
    assert _files(strict_dir) == ["near_miss.csv"]


def test_existing_output_exits_2_and_changes_nothing(tmp_path: Path) -> None:
    src = _copy("company_x_orders.csv", tmp_path)
    (tmp_path / "company_x_orders.parquet").write_bytes(b"old")
    result = _cli(src)
    assert result.exit_code == 2
    assert "--overwrite" in result.stderr and result.stdout == ""
    assert (tmp_path / "company_x_orders.parquet").read_bytes() == b"old"
    assert _files(tmp_path) == ["company_x_orders.csv", "company_x_orders.parquet"]


def test_overwrite_replaces_and_removes_stale_rejects(tmp_path: Path) -> None:
    src = tmp_path / "orders.csv"
    good_rows = [f"{i},{i}" for i in range(1, 101)]
    src.write_text(
        "id,qty\n" + "\n".join([*good_rows, "101,lots"]) + "\n", encoding="utf-8"
    )
    assert _cli(src).exit_code == 0
    assert (tmp_path / "orders_rejects.csv").exists()

    src.write_text("id,qty\n" + "\n".join(good_rows) + "\n", encoding="utf-8")
    assert _cli(src).exit_code == 2  # outputs exist
    assert (tmp_path / "orders_rejects.csv").exists()
    result = _cli(src, "--overwrite")
    assert result.exit_code == 0, result.stderr
    assert not (tmp_path / "orders_rejects.csv").exists()  # stale one removed
    assert pl.read_parquet(tmp_path / "orders.parquet").height == 100


def test_zero_rejects_writes_no_rejects_file(tmp_path: Path) -> None:
    src = _copy("crlf.csv", tmp_path)
    result = _cli(src)
    assert result.exit_code == 0
    assert _files(tmp_path) == ["crlf.csv", "crlf.parquet", "crlf.sql"]
    assert "none (no rejects)" in result.stderr


def test_missing_input_exits_3(tmp_path: Path) -> None:
    result = _cli(tmp_path / "nope.csv")
    assert result.exit_code == 3
    assert result.stderr.startswith("neatload: error: ") and "nope.csv" in result.stderr
    assert "Traceback" not in result.stderr


def test_binary_input_exits_3(tmp_path: Path) -> None:
    src = tmp_path / "image.csv"
    src.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00")
    result = _cli(src)
    assert result.exit_code == 3
    assert "binary" in result.stderr
    assert _files(tmp_path) == ["image.csv"]


@pytest.mark.parametrize(
    ("args", "flag"),
    [
        (["--min-match", "1.5"], "--min-match"),
        (["--decimal-sep", ";"], "--decimal-sep"),
        (["--sql-dialect", "oracle"], "--sql-dialect"),
        (["--sample-rows", "0"], "--sample-rows"),
        (["--batch-rows", "0"], "--batch-rows"),
    ],
)
def test_bad_options_exit_2(tmp_path: Path, args: list[str], flag: str) -> None:
    src = _copy("crlf.csv", tmp_path)
    result = _cli(src, *args)
    assert result.exit_code == 2
    assert flag in result.stderr
    assert _files(tmp_path) == ["crlf.csv"]


# --- options --------------------------------------------------------------


def test_custom_paths_and_table_name(tmp_path: Path) -> None:
    src = _copy("crlf.csv", tmp_path)
    out = tmp_path / "out" / "clean.parquet"
    result = _cli(src, "--output", out, "--table-name", "order", "--quiet")
    assert result.exit_code == 0
    assert (tmp_path / "out" / "clean.sql").exists()
    assert 'CREATE TABLE "order" (' in result.stdout
    assert result.stderr == ""  # --quiet


def test_quiet_still_prints_errors(tmp_path: Path) -> None:
    result = _cli(tmp_path / "nope.csv", "--quiet")
    assert result.exit_code == 3 and "nope.csv" in result.stderr


def test_output_cannot_be_the_input(tmp_path: Path) -> None:
    src = _copy("crlf.csv", tmp_path)
    result = _cli(src, "--output", src)
    assert result.exit_code == 2 and "input" in result.stderr


def test_non_ascii_file_name_keeps_stderr_ascii(tmp_path: Path) -> None:
    src = tmp_path / "café.csv"
    shutil.copy(DATA_DIR / "crlf.csv", src)
    result = _cli(src)
    assert result.exit_code == 0
    assert result.stderr.isascii() and result.stdout.isascii()
    assert "caf\\xe9" in result.stdout


# --- crashes --------------------------------------------------------------


def _boom(*args: object, **kwargs: object) -> str:
    raise RuntimeError("disk on fire")


def test_crash_mid_run_leaves_no_partial_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _copy("company_x_orders.csv", tmp_path)
    monkeypatch.setattr(
        neatload.pipeline, "render_sql", _boom
    )  # after Parquet is written
    result = _cli(src)
    assert result.exit_code == EXIT_INTERNAL_ERROR
    assert "disk on fire" in result.stderr and "NEATLOAD_DEBUG=1" in result.stderr
    assert "Traceback" not in result.stderr
    assert _files(tmp_path) == ["company_x_orders.csv"]  # no outputs, no temp files


def test_debug_env_shows_the_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _copy("crlf.csv", tmp_path)
    monkeypatch.setattr(neatload.pipeline, "render_sql", _boom)
    result = _cli(src, env={"NEATLOAD_DEBUG": "1"})
    assert isinstance(result.exception, RuntimeError)


def test_real_stdout_is_byte_identical_to_the_sql_file(tmp_path: Path) -> None:
    """A real process, not CliRunner: on Windows a text-mode stdout would turn
    \\n into \\r\\n, so `neatload x.csv > x.sql` must write raw bytes."""
    src = _copy("crlf.csv", tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from neatload.cli import main; main()",
            str(src),
            "--quiet",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == b""
    assert proc.stdout == (tmp_path / "crlf.sql").read_bytes()
    assert b"\r\n" not in proc.stdout


def test_long_headers_are_capped_and_listed_as_renames(tmp_path: Path) -> None:
    prefix = "Total amount invoiced to the customer for the billing period ending in"
    src = tmp_path / "long.csv"
    src.write_text(f"{prefix} March,{prefix} April\n1,2\n", encoding="utf-8")
    result = _cli(src)
    assert result.exit_code == 0, result.stderr
    names = pl.read_parquet(tmp_path / "long.parquet").columns
    assert len(set(names)) == 2 and all(len(n) <= 63 for n in names)
    assert "Header renames:" in result.stderr
    for name in names:
        assert f"->  {name}" in result.stderr
        assert f"    {name} BIGINT NOT NULL" in result.stdout


# --- batches (--batch-rows) -------------------------------------------------

TIMING_FIELDS = {"duration_seconds", "stage_seconds", "generated_at", "temp_bytes"}


def _run_in(folder: Path, fixture: str, *args: str) -> dict[str, object]:
    """Run the CLI on a fixture copy; return everything a batch size must not change."""
    folder.mkdir()
    src = _copy(fixture, folder)
    result = _cli(src, "--report-json", folder / "report.json", *args)
    stem = src.stem
    rejects = folder / f"{stem}_rejects.csv"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    for key in TIMING_FIELDS:
        report.pop(key)
    return {
        "exit": result.exit_code,
        "stdout": _without_timestamp(result.stdout),
        "parquet": pl.read_parquet(folder / f"{stem}.parquet"),
        "rejects": rejects.read_bytes() if rejects.exists() else None,
        "report": json.dumps(report, sort_keys=True).replace(
            str(folder).replace("\\", "\\\\"), ""
        ),
    }


def _assert_same(a: dict[str, object], b: dict[str, object]) -> None:
    pa_, pb = a.pop("parquet"), b.pop("parquet")
    assert isinstance(pa_, pl.DataFrame) and isinstance(pb, pl.DataFrame)
    assert pa_.schema == pb.schema and pa_.equals(pb)
    assert a == b


@pytest.mark.parametrize("fixture", ["company_x_orders.csv", "ragged_rows.csv"])
@pytest.mark.parametrize("batch_rows", ["1", "2", "7"])
def test_tiny_batches_give_the_same_results(
    tmp_path: Path, fixture: str, batch_rows: str
) -> None:
    one_batch = _run_in(tmp_path / "one", fixture)
    tiny = _run_in(tmp_path / "tiny", fixture, "--batch-rows", batch_rows)
    _assert_same(one_batch, tiny)


def test_no_good_rows_at_all(tmp_path: Path) -> None:
    src = tmp_path / "all_ragged.csv"
    src.write_text("a,b\n1,2,3\n4\n5,6,7\n", encoding="utf-8")
    result = _cli(src, "--batch-rows", "2")
    assert result.exit_code == 1  # 100% rejected
    df = pl.read_parquet(tmp_path / "all_ragged.parquet")
    assert df.height == 0 and df.columns == ["a", "b"]
    with (tmp_path / "all_ragged_rejects.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["_record_number"] for r in rows] == ["1", "2", "3"]


def test_widest_decimal_in_a_later_batch_sets_the_scale(tmp_path: Path) -> None:
    src = tmp_path / "prices.csv"
    rows = [f"{i},1.5" for i in range(1, 101)] + ["101,2.125"]
    src.write_text("id,price\n" + "\n".join(rows) + "\n", encoding="utf-8")
    result = _cli(src, "--batch-rows", "10", "--sample-rows", "50")
    assert result.exit_code == 0, result.stderr
    price = pl.read_parquet(tmp_path / "prices.parquet")["price"]
    assert price.dtype == pl.Decimal(8, 3)  # 1 + 3 + 4 headroom
    assert str(price[-1]) == "2.125"  # not rounded


def test_too_wide_decimal_error_is_the_same_in_batches(tmp_path: Path) -> None:
    src = tmp_path / "wide.csv"
    rows = [f"{i},1.5" for i in range(1, 101)] + [
        "101,1" + "2" * 40 + ".5",
        "102,9" * 1,
    ]
    src.write_text("id,price\n" + "\n".join(rows) + "\n", encoding="utf-8")
    whole = _cli(src, "--sample-rows", "50")
    batched = _cli(src, "--sample-rows", "50", "--batch-rows", "3")
    assert whole.exit_code == batched.exit_code == 2
    assert whole.stderr == batched.stderr and "price" in whole.stderr


def test_crash_inside_a_batch_leaves_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error raised while Polars is pulling batches into the Parquet sink
    still becomes exit 4, and nothing (final or temp) is left behind."""
    import neatload.validate

    real = neatload.validate._plans
    calls = {"n": 0}

    def flaky(*args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == 4:  # 1 schema probe, then batches: fail in the 3rd
            raise RuntimeError("disk on fire")
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(neatload.validate, "_plans", flaky)
    src = _copy("company_x_orders.csv", tmp_path)
    result = _cli(src, "--batch-rows", "50")
    assert result.exit_code == EXIT_INTERNAL_ERROR
    assert "disk on fire" in result.stderr
    assert _files(tmp_path) == ["company_x_orders.csv"]


# --- version ----------------------------------------------------------------


def test_version_flag_prints_the_package_version() -> None:
    import importlib.metadata
    import tomllib

    pyproject = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8")
    )
    expected = pyproject["project"]["version"]
    assert expected == "0.1.0"
    assert (
        importlib.metadata.version("neatload") == expected
    )  # installed metadata in sync
    result = _cli("--version")  # no INPUT needed
    assert result.exit_code == 0
    assert result.stdout == f"neatload {expected}\n"


def test_sql_header_carries_the_version(company_x: tuple[Result, Path]) -> None:
    result, _ = company_x
    assert result.stdout.startswith("-- Generated by neatload 0.1.0 (postgres)\n")
