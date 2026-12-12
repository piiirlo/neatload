"""Tests for neatload.validate: casting, rejects, and good-row stats."""

import csv
import io
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from neatload.clean import resolve_decimal_types
from neatload.io import PrepassResult, prepass
from neatload.models import (
    ColumnSpec,
    ColumnType,
    NeatloadConfig,
    RunReport,
    TableSchema,
)
from neatload.rules import (
    NULL_TOKENS,
    clean_text,
    is_null,
    parse_bool,
    parse_date,
    parse_decimal,
    parse_int,
)
from neatload.sniff import sniff
from neatload.validate import REJECT_COLUMNS, ValidationRun, run_validation
from tests.fixtures.expected import EXPECTED_REJECTS
from tests.fixtures.load import read_rows
from tests.fixtures.make_fixtures import DATA_DIR

COMPANY_X = DATA_DIR / "company_x_orders.csv"

# good rows, rejects (as the csv module reads them), run stats
CompanyX = tuple[pl.DataFrame, list[dict[str, str]], ValidationRun]


def _schema(prep: PrepassResult) -> TableSchema:
    schema = sniff(
        prep.header, prep.sample, NeatloadConfig(input_path=prep.source)
    ).schema
    return resolve_decimal_types(prep.scan(), schema, NULL_TOKENS)


def _run(
    path: Path, tmp_path: Path
) -> tuple[pl.DataFrame, list[dict[str, str]], ValidationRun]:
    """Validate a file; return good rows, rejects (as the csv module reads them), stats."""
    rejects_path = tmp_path / "rejects.csv"
    parquet_path = tmp_path / "good.parquet"
    with prepass(path) as prep:
        result = run_validation(
            prep,
            _schema(prep),
            NULL_TOKENS,
            rejects_path=rejects_path,
            parquet_path=parquet_path,
        )
    good = pl.read_parquet(parquet_path)
    with rejects_path.open(encoding="utf-8", newline="") as f:
        rejects = list(csv.DictReader(f))
    return good, rejects, result


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "in.csv"
    path.write_text(text, encoding="utf-8", newline="")
    return path


def _reference(spec: ColumnSpec, raw: str) -> object:
    """What the Python rules say a raw value should become."""
    if is_null(raw):
        return None
    value = clean_text(raw)
    match spec.type:
        case ColumnType.string:
            return value.lower() if spec.semantic_type == "email" else value
        case ColumnType.boolean:
            return parse_bool(value, allow_numeric=True)
        case ColumnType.integer:
            return parse_int(
                value, thousands_sep="," if spec.decimal_sep == "." else "."
            )
        case ColumnType.decimal:
            return parse_decimal(value, decimal_sep=spec.decimal_sep or ".")
        case ColumnType.date:
            return parse_date(value, spec.date_order)
    raise AssertionError(spec.type)


# --- Company X ------------------------------------------------------------


@pytest.fixture(scope="module")
def company_x(tmp_path_factory: pytest.TempPathFactory) -> CompanyX:
    return _run(COMPANY_X, tmp_path_factory.mktemp("company_x"))


def test_company_x_rejects_exactly_the_expected_records(company_x: CompanyX) -> None:
    _, rejects, result = company_x
    assert [r["_record_number"] for r in rejects] == ["13", "17", "21"]
    assert list(rejects[0]) == REJECT_COLUMNS
    raw_ids = [next(csv.reader([r["_raw"]]))[0] for r in rejects]
    assert raw_ids == list(EXPECTED_REJECTS["company_x_orders.csv"])
    assert result.rows_good == 397


def test_company_x_reasons(company_x: CompanyX) -> None:
    _, rejects, _ = company_x
    assert [r["_reasons"] for r in rejects] == [
        "order_date: '2024-13-45' is not a valid date",
        "price: 'twelve dollars' is not a valid decimal",
        "qty: 'lots' is not a valid integer",
    ]
    for reject, column in zip(
        rejects, EXPECTED_REJECTS["company_x_orders.csv"].values()
    ):
        assert reject["_reasons"].startswith(f"{column}: ")


def test_company_x_raw_round_trips_to_the_original_record(company_x: CompanyX) -> None:
    _, rejects, _ = company_x
    _, *rows = read_rows("company_x_orders.csv")
    for reject in rejects:
        record = int(reject["_record_number"])
        assert next(csv.reader([reject["_raw"]])) == rows[record - 1]
        assert reject["_line_number"] == str(record + 1)  # no multi-line fields here


def test_company_x_spot_checks(company_x: CompanyX) -> None:
    good, _, _ = company_x
    rows = {r["order_id"]: r for r in good.iter_rows(named=True)}
    assert rows[1001] == {
        "order_id": 1001,
        "order_date": date(2024, 1, 1),
        "customer_email": "alice0@example.com",
        "price": Decimal("0.00"),
        "qty": 1,
        "zip": "02134",
        "shipped": True,
    }
    assert rows[1002]["order_date"] == date(2024, 1, 2)  # 01/02/2024, month-first
    assert rows[1002]["customer_email"] == "bob1@example.com"  # padded, mixed case
    assert rows[1002]["price"] == Decimal("1.37")
    assert rows[1004]["price"] == Decimal("-4.11")  # (4.11)
    assert rows[1005]["qty"] is None  # "-"
    assert rows[1006]["customer_email"] is None  # "--"
    assert rows[1008]["order_date"] is None  # "#N/A"
    assert rows[1010]["price"] is None  # ""
    assert rows[1003]["zip"] is None  # "null"
    assert rows[1007]["shipped"] is None  # "None"
    assert rows[1015]["order_date"] == date(2024, 1, 15)
    assert rows[1024]["order_date"] == date(2024, 1, 24)


def test_company_x_every_value_matches_the_python_rules(company_x: CompanyX) -> None:
    good, _, _ = company_x
    with prepass(COMPANY_X) as prep:
        schema = _schema(prep)
    _, *rows = read_rows("company_x_orders.csv")
    rejected = {13, 17, 21}
    expected = [row for i, row in enumerate(rows, start=1) if i not in rejected]
    assert good.height == len(expected)
    for col_index, spec in enumerate(schema.columns):
        want = [_reference(spec, row[col_index]) for row in expected]
        assert good[spec.name].to_list() == want, spec.name


def test_company_x_good_rows_keep_file_order(company_x: CompanyX) -> None:
    good, _, _ = company_x
    ids = good["order_id"].to_list()
    assert ids == sorted(ids)
    assert good.columns == [
        "order_id", "order_date", "customer_email", "price", "qty", "zip", "shipped",
    ]  # fmt: skip


def test_company_x_good_row_types(company_x: CompanyX) -> None:
    good, _, _ = company_x
    assert good.schema["order_id"] == pl.Int64
    assert good.schema["order_date"] == pl.Date
    assert isinstance(good.schema["price"], pl.Decimal)
    assert good.schema["shipped"] == pl.Boolean
    assert good.schema["zip"] == pl.String


def test_company_x_stats(company_x: CompanyX) -> None:
    good, _, result = company_x
    for name in good.columns:
        assert result.columns[name].null_count == good[name].null_count(), name
    assert result.columns["order_id"].null_count == 0
    assert (result.columns["qty"].min, result.columns["qty"].max) == (1, 12)
    assert result.columns["order_date"].min == date(2024, 1, 1)
    assert result.columns["order_date"].max == good["order_date"].max()
    assert result.columns["price"].min == good["price"].min()
    assert result.columns["zip"].min is None  # no min/max for strings


# --- rejects file rules ---------------------------------------------------


def test_two_failures_in_one_row_give_one_reject_with_both_reasons(
    tmp_path: Path,
) -> None:
    lines = ["id,price,qty", *(f"{i},${i}.50,{i}" for i in range(1, 60))]
    lines[5] = "5,twelve,lots"
    _, rejects, result = _run(_write(tmp_path, "\n".join(lines) + "\n"), tmp_path)
    assert len(rejects) == 1
    assert rejects[0]["_record_number"] == "5"
    assert rejects[0]["_reasons"] == (
        "price: 'twelve' is not a valid decimal | qty: 'lots' is not a valid integer"
    )
    assert result.rows_good == 58


def test_ragged_and_cast_failures_share_one_file_in_record_order(
    tmp_path: Path,
) -> None:
    lines = [
        "id,qty,note",
        *(f"{i},{i},ok" for i in range(1, 200)),
    ]  # 2 bad qty: 99% ok
    lines[2] = "2,two,ok"  # cast failure
    lines[3] = "3,3"  # short
    lines[5] = '5,"multi\nline",ok'  # cast failure on a two-line record
    lines[6] = "6,6,ok,extra"  # long
    lines[8] = '8,"x"y,ok'  # malformed quoting
    _, rejects, result = _run(_write(tmp_path, "\n".join(lines) + "\n"), tmp_path)
    assert [r["_record_number"] for r in rejects] == ["2", "3", "5", "6", "8"]
    reasons = [r["_reasons"] for r in rejects]
    assert reasons[0] == "qty: 'two' is not a valid integer"
    assert reasons[1] == "expected 3 fields, got 2"
    assert reasons[2] == "qty: 'multi\nline' is not a valid integer"
    assert reasons[3] == "expected 3 fields, got 4"
    assert reasons[4].startswith("malformed quoting: ")
    # record 5 spans lines 6-7, so record 6 starts on line 8
    assert [r["_line_number"] for r in rejects] == ["3", "4", "6", "8", "10"]
    assert [r["_raw"] for r in rejects[:4]] == [
        "2,two,ok",
        "3,3",
        '5,"multi\nline",ok',
        "6,6,ok,extra",
    ]
    assert result.rows_good == 194


def test_no_rejects_writes_header_only(tmp_path: Path) -> None:
    _, rejects, result = _run(DATA_DIR / "crlf.csv", tmp_path)
    assert rejects == []
    assert (tmp_path / "rejects.csv").read_text(encoding="utf-8").splitlines() == [
        ",".join(REJECT_COLUMNS)
    ]
    assert result.rows_good == 4


def test_rejects_file_is_utf8_and_keeps_cp1252_text(tmp_path: Path) -> None:
    path = tmp_path / "in.csv"
    lines = ["id,qty,name", *(f"{i},{i},plain" for i in range(1, 60)), "60,oops,café"]
    path.write_bytes(("\n".join(lines) + "\n").encode("cp1252"))
    _, rejects, _ = _run(path, tmp_path)
    assert rejects[0]["_raw"] == "60,oops,café"


def test_raw_quotes_fields_that_need_it(tmp_path: Path) -> None:
    lines = ["id,qty,note", *(f"{i},{i},ok" for i in range(1, 60))]
    lines[1] = '1,bad,"has ""quotes"", commas"'
    _, rejects, _ = _run(_write(tmp_path, "\n".join(lines) + "\n"), tmp_path)
    assert rejects[0]["_raw"] == '1,bad,"has ""quotes"", commas"'
    assert (
        next(csv.reader(io.StringIO(rejects[0]["_raw"])))[2] == 'has "quotes", commas'
    )


def test_string_only_schema_never_rejects(tmp_path: Path) -> None:
    _, rejects, result = _run(DATA_DIR / "emails_messy.csv", tmp_path)
    assert rejects == []
    assert result.rows_good == 6


def test_good_rows_have_no_internal_columns(tmp_path: Path) -> None:
    good, _, _ = _run(DATA_DIR / "ragged_rows.csv", tmp_path)
    assert good.columns == ["id", "name", "quantity"]
    assert good["id"].to_list() == [1, 2, 3, 6, 7, 8]


def test_company_x_cleanup_counts(company_x: CompanyX) -> None:
    """Counts from the single pass match counts computed from the raw file."""
    _, _, result = company_x
    _, *rows = read_rows("company_x_orders.csv")
    good = [row for i, row in enumerate(rows, start=1) if i not in {13, 17, 21}]
    col = {
        name: i
        for i, name in enumerate(["id", "date", "email", "price", "qty", "zip", "ship"])
    }

    def count(column: str, test: Callable[[str], bool]) -> int:
        return sum(1 for row in good if test(row[col[column]]))

    def parsed(value: str) -> bool:
        return not is_null(value)

    price = result.columns["price"].cleanups
    assert price["currency removed"] == count("price", lambda v: parsed(v) and "$" in v)
    assert price["(x) -> -x"] == count("price", lambda v: parsed(v) and "(" in v)
    # Company X prices stay under 1,000, so this one is 0 and left out.
    assert price.get("thousands ',' removed", 0) == count(
        "price", lambda v: parsed(v) and "," in v
    )
    assert price["nulls from tokens"] == count("price", is_null)

    email = result.columns["customer_email"].cleanups
    assert email["whitespace trimmed"] == count("email", lambda v: v != v.strip())
    assert email["lowercased"] == count(
        "email", lambda v: parsed(v) and clean_text(v) != clean_text(v).lower()
    )
    dates = result.columns["order_date"].cleanups
    assert dates["reformatted to ISO"] == count(
        "date", lambda v: parsed(v) and "/" in v
    )
    assert "whitespace trimmed" not in dates  # nothing to trim: zero counts are dropped
    assert result.columns["order_id"].cleanups == {}
    for name, stats in result.columns.items():
        assert stats.cleanups.get("nulls from tokens", 0) == stats.null_count, name


def test_cleanups_land_in_report_json(tmp_path: Path) -> None:
    from neatload.pipeline import to_parquet

    src = tmp_path / "orders.csv"
    src.write_bytes((DATA_DIR / "company_x_orders.csv").read_bytes())
    result = to_parquet(
        NeatloadConfig(input_path=src, report_json=tmp_path / "report.json")
    )
    report = RunReport.model_validate_json(
        (tmp_path / "report.json").read_text(encoding="utf-8")
    )
    assert report.cleaning == result.report.cleaning
    assert report.cleaning["price"]["(x) -> -x"] > 0
