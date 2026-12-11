"""Tests for neatload.sniff: type inference from the pre-pass sample."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from neatload.io import prepass
from neatload.models import (
    ColumnSpec,
    ColumnType,
    DateOrder,
    NearMissWarning,
    NeatloadConfig,
)
from neatload.rules import AmbiguousDateOrderError, AmbiguousDecimalSepError
from neatload.sniff import SniffResult, sniff, sniff_column
from tests.fixtures.expected import (
    EXPECTED,
    EXPECTED_EXIT_CODES,
    EXPECTED_SEMANTIC,
    EXPECTED_WARNINGS,
)
from tests.fixtures.make_fixtures import DATA_DIR


def _config(**kwargs: object) -> NeatloadConfig:
    return NeatloadConfig(input_path=Path("in.csv"), **kwargs)  # type: ignore[arg-type]


def _sniff_file(path: Path, **kwargs: object) -> SniffResult:
    with prepass(path) as result:
        return sniff(result.header, result.sample, _config(**kwargs))


def _types(result: SniffResult) -> dict[str, str]:
    return {c.name: c.type.value for c in result.schema.columns}


def _col(
    values: list[str], **kwargs: object
) -> tuple[ColumnSpec, NearMissWarning | None]:
    return sniff_column("c", "c", values, _config(**kwargs))


# --- every fixture --------------------------------------------------------

AUTO_OK = sorted(name for name in EXPECTED if EXPECTED_EXIT_CODES.get(name) != 2)


@pytest.mark.parametrize("name", AUTO_OK)
def test_fixture_types(name: str) -> None:
    assert _types(_sniff_file(DATA_DIR / name)) == EXPECTED[name]


@pytest.mark.parametrize("name", AUTO_OK)
def test_fixture_semantic_types(name: str) -> None:
    result = _sniff_file(DATA_DIR / name)
    semantic = {
        c.name: c.semantic_type for c in result.schema.columns if c.semantic_type
    }
    assert semantic == EXPECTED_SEMANTIC.get(name, {})


@pytest.mark.parametrize("name", AUTO_OK)
def test_fixture_warnings(name: str) -> None:
    result = _sniff_file(DATA_DIR / name)
    got = {
        w.column: (w.almost_type.value, w.match_rate, tuple(w.examples))
        for w in result.warnings
    }
    assert got == EXPECTED_WARNINGS.get(name, {})


def test_fixture_original_names_kept() -> None:
    result = _sniff_file(DATA_DIR / "ugly_headers.csv")
    assert result.schema.header_map()[0] == (" Order Date ", "order_date")


def test_ambiguous_fixture_raises_in_auto_mode() -> None:
    with pytest.raises(AmbiguousDateOrderError, match="order_date") as exc:
        _sniff_file(DATA_DIR / "dates_ambiguous.csv")
    assert exc.value.exit_code == EXPECTED_EXIT_CODES["dates_ambiguous.csv"]


@pytest.mark.parametrize("order", [DateOrder.mdy, DateOrder.dmy])
def test_ambiguous_fixture_with_explicit_order(order: DateOrder) -> None:
    result = _sniff_file(DATA_DIR / "dates_ambiguous.csv", date_order=order)
    assert _types(result) == EXPECTED["dates_ambiguous.csv"]
    assert result.schema.column("order_date").date_order is order


@pytest.mark.parametrize(
    ("name", "column", "order"),
    [
        ("dates_mixed_iso_us.csv", "order_date", DateOrder.mdy),
        ("dates_dd_mm.csv", "order_date", DateOrder.dmy),
        ("dates_dash_us.csv", "order_date", DateOrder.mdy),
        ("company_x_orders.csv", "order_date", DateOrder.mdy),
        ("ugly_headers.csv", "order_date", None),  # ISO only
    ],
)
def test_fixture_date_order(name: str, column: str, order: DateOrder | None) -> None:
    assert _sniff_file(DATA_DIR / name).schema.column(column).date_order is order


@pytest.mark.parametrize(
    ("name", "sep", "precision", "scale"),
    [("prices_us.csv", ".", 13, 2), ("prices_european.csv", ",", 13, 2)],
)
def test_fixture_decimal_details(
    name: str, sep: str, precision: int, scale: int
) -> None:
    price = _sniff_file(DATA_DIR / name).schema.column("price")
    assert (price.decimal_sep, price.precision, price.scale) == (sep, precision, scale)


def test_near_miss_message_and_strict_flag_data() -> None:
    (warning,) = _sniff_file(DATA_DIR / "near_miss.csv").warnings
    assert "event_date" in warning.message and "90.0%" in warning.message


# --- the sample covers the whole file -------------------------------------


def test_reservoir_sample_catches_format_change_in_last_5_percent(
    tmp_path: Path,
) -> None:
    """Rows 1-95,000 are ISO dates and whole quantities. The last 5% switch to
    day-first dates and decimal quantities. A head-only sample would see only
    the first kind and pick the wrong order and type."""
    n, switch = 100_000, 95_000
    start = date(2020, 1, 1)
    lines = ["id,ship_date,qty"]
    for i in range(1, n + 1):
        day = start + timedelta(days=i % 2_000)
        if i <= switch:
            lines.append(f"{i},{day.isoformat()},{i % 50}")
        else:
            lines.append(f"{i},{day.strftime('%d/%m/%Y')},{i % 50}.5")
    path = tmp_path / "drift.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")

    with prepass(path) as result:
        late = [row for row in result.sample if int(row[0]) > switch]
        assert len(late) > 300  # ~500 expected from a 10,000-row uniform sample
        schema = sniff(result.header, result.sample, _config()).schema

    assert schema.column("ship_date").type is ColumnType.date
    assert schema.column("ship_date").date_order is DateOrder.dmy
    assert schema.column("qty").type is ColumnType.decimal


# --- column rules ---------------------------------------------------------


def test_all_null_column_is_string() -> None:
    spec, warning = _col(["", "N/A", "null"])
    assert spec.type is ColumnType.string and warning is None


def test_zero_one_column_is_integer() -> None:
    assert _col(["1", "0", "0", "1"])[0].type is ColumnType.integer


def test_zero_one_with_words_is_boolean() -> None:
    assert _col(["yes", "no", "1", "0", "Y"])[0].type is ColumnType.boolean


def test_leading_zero_ids_stay_string() -> None:
    spec, warning = _col(["00123", "00456", "00789"])
    assert spec.type is ColumnType.string and warning is None


def test_integers_beat_decimals() -> None:
    assert _col(["1", "-2", "1,000,000"])[0].type is ColumnType.integer


def test_min_match_threshold() -> None:
    values = [str(i) for i in range(49)] + ["oops"]  # 98% integers
    assert _col(values)[0].type is ColumnType.integer
    spec, warning = _col(values, min_match=0.99)
    assert spec.type is ColumnType.string
    assert warning is not None and warning.almost_type is ColumnType.integer
    assert warning.match_rate == pytest.approx(0.98) and warning.examples == ["oops"]


def test_below_80_percent_gives_no_warning() -> None:
    values = [str(i) for i in range(7)] + ["a", "b", "c"]  # 70%
    spec, warning = _col(values)
    assert spec.type is ColumnType.string and warning is None


def test_near_miss_examples_capped_at_three_distinct() -> None:
    values = [str(i) for i in range(17)] + ["x", "x", "y", "z", "w"]  # 17/22 = 77%
    assert _col(values)[1] is None
    values = [str(i) for i in range(40)] + ["x", "x", "y", "z", "w"]  # 40/45 = 89%
    warning = _col(values)[1]
    assert warning is not None and warning.examples == ["x", "y", "z"]


def test_null_tokens_ignored_for_match_rate() -> None:
    assert _col(["1", "2", "N/A", "", "-", "null"])[0].type is ColumnType.integer


def test_custom_null_tokens() -> None:
    assert _col(["1", "2", "MISSING"])[0].type is ColumnType.string
    assert (
        _col(["1", "2", "MISSING"], null_tokens=["missing"])[0].type
        is ColumnType.integer
    )


def test_timestamp_columns() -> None:
    naive = _col(["2024-01-15 10:30", "2024-01-16T11:00:00"])[0]
    assert naive.type is ColumnType.timestamp and naive.timezone_aware is False
    aware = _col(["2024-01-15T10:30:00Z", "2024-01-16T11:00:00+02:00"])[0]
    assert aware.type is ColumnType.timestamp and aware.timezone_aware is True


def test_mixed_naive_and_aware_timestamps_is_a_near_miss() -> None:
    values = ["2024-01-15T10:30:00Z"] * 9 + ["2024-01-15 10:30"]
    spec, warning = _col(values)
    assert spec.type is ColumnType.string
    assert warning is not None and warning.almost_type is ColumnType.timestamp


def test_email_needs_min_match() -> None:
    assert _col(["a@x.com", " B@Y.ORG ", "n/a"])[0].semantic_type == "email"
    assert _col(["a@x.com", "b@y.org", "call me"])[0].semantic_type is None


def test_explicit_decimal_sep() -> None:
    spec = _col(["1,5", "2,25"], decimal_sep=",")[0]
    assert spec.type is ColumnType.decimal and spec.decimal_sep == ","


# --- ambiguity is raised only when it matters -----------------------------


def test_thousands_only_column_raises() -> None:
    with pytest.raises(AmbiguousDecimalSepError, match="amount"):
        sniff_column("amount", "Amount", ["1,234", "5,000", "12,500"], _config())


def test_thousands_only_column_resolved_by_flag() -> None:
    spec = sniff_column(
        "amount", "Amount", ["1,234", "5,000"], _config(decimal_sep=".")
    )[0]
    assert spec.type is ColumnType.integer
    spec = sniff_column(
        "amount", "Amount", ["1,234", "5,000"], _config(decimal_sep=",")
    )[0]
    assert spec.type is ColumnType.decimal


def test_text_column_with_one_number_does_not_raise() -> None:
    values = ["red", "green", "blue", "1,234", "teal", "navy"]
    assert _col(values)[0].type is ColumnType.string


def test_text_column_with_one_ambiguous_date_does_not_raise() -> None:
    values = ["red", "green", "blue", "01/02/2024", "teal", "navy"]
    assert _col(values)[0].type is ColumnType.string


def test_sniff_names_and_order() -> None:
    result = sniff(
        ["Order ID", "price", "Price ($)"], [["1", "2.00", "3.00"]], _config()
    )
    assert [c.name for c in result.schema.columns] == ["order_id", "price", "price_2"]
    assert [c.original_name for c in result.schema.columns] == [
        "Order ID",
        "price",
        "Price ($)",
    ]
