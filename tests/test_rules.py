"""Unit tests for neatload.rules: pure, value-level parsing rules."""

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from neatload.errors import AmbiguityError
from neatload.models import DateOrder, DecimalSep
from neatload.rules import (
    MAX_IDENTIFIER_BYTES,
    NULL_TOKENS,
    AmbiguousDateOrderError,
    AmbiguousDecimalSepError,
    ConflictingDateOrderError,
    clean_text,
    decide_date_order,
    decimal_precision_scale,
    detect_decimal_sep,
    is_email,
    is_null,
    normalize_header,
    normalize_headers,
    parse_bool,
    parse_date,
    parse_decimal,
    parse_int,
    parse_timestamp,
)
from tests.fixtures.expected import EXPECTED_HEADER_MAP, NULL_TOKEN_VARIANTS
from tests.fixtures.load import read_column, read_rows

# --- whitespace and null tokens -------------------------------------------


def test_clean_text_replaces_nbsp_then_strips() -> None:
    assert clean_text("  Eve@Example.net\t") == "Eve@Example.net"


def test_null_tokens_match_claude_md() -> None:
    assert NULL_TOKENS == frozenset(
        {"", "na", "n/a", "null", "none", "nan", "-", "--", "#n/a"}
    )


@pytest.mark.parametrize("token", NULL_TOKEN_VARIANTS)
def test_every_fixture_null_spelling_is_null(token: str) -> None:
    assert is_null(token)


def test_null_tokens_fixture_columns_are_null_except_real_rows() -> None:
    for column in ("quantity", "name"):
        values = read_column("null_tokens.csv", column)
        assert [v for v in values if not is_null(v)] == values[:2]


@pytest.mark.parametrize("value", ["0", "nil", "N.A.", "?", "widget", "none of them"])
def test_non_tokens_are_not_null(value: str) -> None:
    assert not is_null(value)


def test_null_tokens_are_configurable() -> None:
    assert is_null("MISSING", tokens={"missing"})
    assert not is_null("NA", tokens={"missing"})


# --- headers --------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        (" Order Date ", "order_date"),
        ("Price ($)", "price"),
        ("Customer  NAME", "customer_name"),
        ("Shipped?", "shipped"),
        ("OrderID", "order_id"),
        ("customerEmail", "customer_email"),
        ("Café Owner", "cafe_owner"),
        ("﻿id", "id"),
        ("2024 sales", "2024_sales"),
    ],
)
def test_normalize_header(raw: str, clean: str) -> None:
    assert normalize_header(raw) == clean


def test_normalize_headers_dedupes_in_order() -> None:
    assert normalize_headers(["price", "Price ($)", "PRICE"]) == [
        "price",
        "price_2",
        "price_3",
    ]


def test_normalize_headers_dedupe_skips_taken_names() -> None:
    assert normalize_headers(["a", "a_2", "a"]) == ["a", "a_2", "a_3"]


def test_normalize_headers_names_empty_columns_by_position() -> None:
    assert normalize_headers(["id", "", "($)"]) == ["id", "column_2", "column_3"]


@pytest.mark.parametrize("name", sorted(EXPECTED_HEADER_MAP))
def test_fixture_headers_normalize_as_expected(name: str) -> None:
    raw_to_clean = EXPECTED_HEADER_MAP[name]
    assert normalize_headers(read_rows(name)[0]) == list(raw_to_clean.values())


# --- booleans -------------------------------------------------------------


def test_booleans_fixture_parses() -> None:
    values = read_column("booleans.csv", "active")
    assert [parse_bool(v) for v in values] == [True, False] * 4


@pytest.mark.parametrize("value", ["true", "FALSE", "t", "F", " yes "])
def test_parse_bool_words(value: str) -> None:
    assert parse_bool(value) is not None


def test_parse_bool_numeric_only_when_allowed() -> None:
    assert parse_bool("1") is None
    assert parse_bool("1", allow_numeric=True) is True
    assert parse_bool("0", allow_numeric=True) is False


@pytest.mark.parametrize("value", ["yess", "2", "", "maybe"])
def test_parse_bool_rejects(value: str) -> None:
    assert parse_bool(value, allow_numeric=True) is None


# --- integers -------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0", 0),
        ("42", 42),
        ("-7", -7),
        ("+3", 3),
        ("1,234", 1234),
        ("1,234,567", 1234567),
    ],
)
def test_parse_int(value: str, expected: int) -> None:
    assert parse_int(value) == expected


@pytest.mark.parametrize("value", ["02134", "00501", "00123", "-007"])
def test_leading_zeros_stay_strings(value: str) -> None:
    assert parse_int(value) is None
    assert parse_decimal(value) is None


def test_zip_fixture_never_parses_leading_zero_values() -> None:
    values = read_column("zip_codes.csv", "zip")
    assert [v for v in values if parse_int(v) is not None] == ["90210", "10001"]


@pytest.mark.parametrize(
    "value", ["12.5", "1,23", "12,34,567", "1 234", "- 5", "abc", ""]
)
def test_parse_int_rejects(value: str) -> None:
    assert parse_int(value) is None


def test_parse_int_european_thousands() -> None:
    assert parse_int("1.234", thousands_sep=".") == 1234
    assert parse_int("1,234", thousands_sep=".") is None


# --- money / decimals -----------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("(45.00)", "-45.00"),
        ("$(7.25)", "-7.25"),
        ("($7.25)", "-7.25"),
        ("-$3.50", "-3.50"),
        ("$12.00", "12.00"),
        ("$1,000,000.99", "1000000.99"),
        ("1,234.50", "1234.50"),
        ("100", "100"),
        ("0.99", "0.99"),
        ("€5", "5"),
        ("£ 3.10", "3.10"),
    ],
)
def test_parse_decimal(value: str, expected: str) -> None:
    result = parse_decimal(value)
    assert result == Decimal(expected)
    assert str(result) == expected  # scale is kept: 12.00 stays 12.00


@pytest.mark.parametrize(
    "value", ["$ 19.99", "19.99 $", "USD 19.99", "19.99 USD", "usd19.99", " $ 19.99 "]
)
def test_spaced_currency(value: str) -> None:
    assert parse_decimal(value) == Decimal("19.99")


@pytest.mark.parametrize(
    "value",
    [
        "1 234.50",
        "19. 99",
        "- 3.50",
        "$$5",
        "twelve dollars",
        "(5",
        "(-5)",
        "1,23.00",
        "$",
        "",
    ],
)
def test_parse_decimal_rejects(value: str) -> None:
    assert parse_decimal(value) is None


def test_us_price_fixture_parses_fully() -> None:
    values = read_column("prices_us.csv", "price")
    assert detect_decimal_sep(values, "price") == "."
    parsed = [parse_decimal(v) for v in values]
    assert None not in parsed
    assert parsed[2] == Decimal("-45.00")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1.234,50", "1234.50"),
        ("12,00", "12.00"),
        ("1.000.000,00", "1000000.00"),
        ("-45,00", "-45.00"),
    ],
)
def test_european_decimal(value: str, expected: str) -> None:
    assert parse_decimal(value, decimal_sep=",") == Decimal(expected)


def test_european_price_fixture_detected_and_parsed() -> None:
    values = read_column("prices_european.csv", "price")
    assert detect_decimal_sep(values, "price") == ","
    assert None not in [parse_decimal(v, decimal_sep=",") for v in values]


def test_european_value_is_not_a_us_decimal() -> None:
    assert parse_decimal("1.234,50") is None


def test_decimal_sep_ambiguous_raises_with_column_and_examples() -> None:
    with pytest.raises(AmbiguousDecimalSepError) as exc:
        detect_decimal_sep(["1,234", "5,000", "12,500"], "amount")
    msg = str(exc.value)
    assert "amount" in msg and "1,234" in msg and "--decimal-sep" in msg
    assert isinstance(exc.value, AmbiguityError) and exc.value.exit_code == 2


def test_decimal_sep_plain_integers_default_to_dot() -> None:
    assert detect_decimal_sep(["1", "250", "-3"], "qty") == "."


def test_decimal_precision_scale() -> None:
    values = [Decimal("1234.5"), Decimal("-0.125"), Decimal(12)]
    # scale 3, widest integer part 4 digits -> 7 digits + 4 headroom
    assert decimal_precision_scale(values) == (11, 3)


def test_decimal_precision_capped_at_38() -> None:
    assert decimal_precision_scale([Decimal("1" * 36 + ".5")]) == (38, 1)


# --- dates ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "order", "expected"),
    [
        ("2024-01-15", None, date(2024, 1, 15)),
        ("2024-1-5", None, date(2024, 1, 5)),
        ("2024/03/09", None, date(2024, 3, 9)),
        ("1/5/2024", DateOrder.mdy, date(2024, 1, 5)),
        ("1/5/2024", DateOrder.dmy, date(2024, 5, 1)),
        ("03/22/2024", DateOrder.mdy, date(2024, 3, 22)),
        ("5-1-2024", DateOrder.dmy, date(2024, 1, 5)),
        ("5.1.2024", DateOrder.dmy, date(2024, 1, 5)),
        ("12-11-2026", DateOrder.mdy, date(2026, 12, 11)),
        ("12-11-2026", DateOrder.dmy, date(2026, 11, 12)),
        ("1.13.2026", DateOrder.mdy, date(2026, 1, 13)),
        ("Jan 5 2024", None, date(2024, 1, 5)),
        ("5 jan 2024", None, date(2024, 1, 5)),
    ],
)
def test_parse_date(value: str, order: DateOrder | None, expected: date) -> None:
    assert parse_date(value, order) == expected


@pytest.mark.parametrize(
    "value",
    [
        "2024-13-45",
        "2024-02-30",
        "TBD",
        "03/22/2024",
        "12-11-2026",
        "5.1.2024",
        "1/5/24",
        "2024-01-15T10:00",
        "01/02-2024",
    ],
)
def test_parse_date_rejects(value: str) -> None:
    # Year-last values fail because no day/month order was given.
    assert parse_date(value, None) is None


def test_unpadded_date_fixture() -> None:
    values = read_column("dates_mixed_iso_us.csv", "order_date")
    order = decide_date_order(values, "order_date")
    assert order is DateOrder.mdy
    assert parse_date("1/5/2024", order) == date(2024, 1, 5)
    assert None not in [parse_date(v, order) for v in values]


def test_dd_mm_fixture_is_day_first() -> None:
    values = read_column("dates_dd_mm.csv", "order_date")
    order = decide_date_order(values, "order_date")
    assert order is DateOrder.dmy
    assert None not in [parse_date(v, order) for v in values]


def test_company_x_dates_are_month_first() -> None:
    values = read_column("company_x_orders.csv", " Order Date ")
    assert decide_date_order(values, "order_date") is DateOrder.mdy


def test_ambiguous_date_column_raises_clear_error() -> None:
    values = read_column("dates_ambiguous.csv", "order_date")
    with pytest.raises(AmbiguousDateOrderError) as exc:
        decide_date_order(values, "order_date")
    msg = str(exc.value)
    assert "order_date" in msg
    assert "01/02/2024" in msg and "03/04/2024" in msg
    assert "--date-order mdy" in msg and "--date-order dmy" in msg
    assert exc.value.exit_code == 2


def test_ambiguous_dates_resolved_by_explicit_order() -> None:
    values = read_column("dates_ambiguous.csv", "order_date")
    assert decide_date_order(values, "order_date", DateOrder.dmy) is DateOrder.dmy
    assert parse_date("01/02/2024", DateOrder.dmy) == date(2024, 2, 1)


def test_conflicting_date_order_raises() -> None:
    with pytest.raises(ConflictingDateOrderError) as exc:
        decide_date_order(["15/01/2024", "01/20/2024"], "shipped_on")
    msg = str(exc.value)
    assert "shipped_on" in msg and "15/01/2024" in msg and "01/20/2024" in msg


def test_date_order_ignores_nulls_and_iso() -> None:
    assert decide_date_order(["2024-01-01", "N/A", ""], "d") is None


def test_dash_us_fixture_is_month_first() -> None:
    values = read_column("dates_dash_us.csv", "order_date")
    order = decide_date_order(values, "order_date")
    assert order is DateOrder.mdy
    assert parse_date("12-11-2026", order) == date(2026, 12, 11)
    assert None not in [parse_date(v, order) for v in values]


@pytest.mark.parametrize(
    ("values", "order"),
    [
        (["12-11-2026", "01-13-2026"], DateOrder.mdy),  # dash, second part > 12
        (["12.11.2026", "13.01.2026"], DateOrder.dmy),  # dot, first part > 12
        (["13-01-2024", "01/02/2024"], DateOrder.dmy),  # separators vote together
    ],
)
def test_every_year_last_separator_votes(values: list[str], order: DateOrder) -> None:
    assert decide_date_order(values, "d") is order


@pytest.mark.parametrize("values", [["12-11-2026", "01-02-2026"], ["05.06.2024"]])
def test_ambiguous_dash_and_dot_dates_raise(values: list[str]) -> None:
    with pytest.raises(AmbiguousDateOrderError, match="--date-order"):
        decide_date_order(values, "d")


def test_dash_and_dot_conflict_raises() -> None:
    with pytest.raises(ConflictingDateOrderError):
        decide_date_order(["13-01-2024", "01.20.2024"], "d")


def test_year_first_dates_never_vote() -> None:
    assert decide_date_order(["2024-01-25", "2024/12/31", "2024-1-5"], "d") is None


# --- leading-zero blocking must not catch normal decimals -----------------


@pytest.mark.parametrize(
    ("value", "decimal_sep", "expected"),
    [
        ("0", ".", "0"),
        ("0.50", ".", "0.50"),
        ("-0.75", ".", "-0.75"),
        ("$0.99", ".", "0.99"),
        ("(0.25)", ".", "-0.25"),
        ("0,50", ",", "0.50"),
    ],
)
def test_zero_led_decimals_parse(
    value: str, decimal_sep: DecimalSep, expected: str
) -> None:
    result = parse_decimal(value, decimal_sep=decimal_sep)
    assert result is not None and str(result) == expected


def test_zero_led_european_decimal_is_detected() -> None:
    assert detect_decimal_sep(["0,50", "12,00"], "price") == ","


@pytest.mark.parametrize("value", ["00123", "007.50", "00,50", "$007.50"])
def test_leading_zero_values_stay_strings(value: str) -> None:
    assert parse_decimal(value) is None
    assert parse_decimal(value, decimal_sep=",") is None
    assert parse_int(value) is None


# --- timestamps -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected", "aware"),
    [
        ("2024-01-15T10:30:00", datetime(2024, 1, 15, 10, 30), False),
        ("2024-01-15 10:30", datetime(2024, 1, 15, 10, 30), False),
        ("2024-1-5 7:05:09.5", datetime(2024, 1, 5, 7, 5, 9, 500000), False),
        ("2024-01-15T10:30:00Z", datetime(2024, 1, 15, 10, 30, tzinfo=UTC), True),
        ("2024-01-15T12:30:00+02:00", datetime(2024, 1, 15, 10, 30, tzinfo=UTC), True),
        ("2024-01-15T05:30:00-0500", datetime(2024, 1, 15, 10, 30, tzinfo=UTC), True),
    ],
)
def test_parse_timestamp(value: str, expected: datetime, aware: bool) -> None:
    assert parse_timestamp(value) == (expected, aware)


@pytest.mark.parametrize(
    "value",
    [
        "2024-01-15",
        "2024-01-15T25:00",
        "2024-02-30 10:00",
        "10:30",
        "01/15/2024 10:30",
        "2024-01-15T10:00+25:00",
        "2024-01-15T10:00+01:99",
    ],
)
def test_parse_timestamp_rejects(value: str) -> None:
    assert parse_timestamp(value) is None


# --- emails ---------------------------------------------------------------


@pytest.mark.parametrize(
    "value", ["a@example.com", " Bob@Example.COM ", "frank+orders@mail.example.net"]
)
def test_is_email(value: str) -> None:
    assert is_email(value)


@pytest.mark.parametrize(
    "value", ["bob", "bob@", "@example.com", "a b@example.com", "a@b"]
)
def test_is_not_email(value: str) -> None:
    assert not is_email(value)


# --- identifier length (Postgres: 63 bytes) -------------------------------

LONG_PREFIX = (
    "Total amount invoiced to the customer for the billing period ending in"  # 70 chars
)


def test_long_headers_sharing_70_chars_get_distinct_capped_names() -> None:
    assert len(LONG_PREFIX) == 70
    raw = [LONG_PREFIX + "March (USD)", LONG_PREFIX + "April (USD)"]
    names = normalize_headers(raw)
    assert len(set(names)) == 2
    for name in names:
        assert len(name.encode("utf-8")) <= MAX_IDENTIFIER_BYTES
        assert name.startswith("total_amount_invoiced_to_the_customer_for")  # readable
    assert normalize_headers(raw) == names  # deterministic


def test_short_headers_are_not_capped() -> None:
    name = "a" * MAX_IDENTIFIER_BYTES
    assert normalize_header(name) == name


def test_capped_name_has_hash_suffix_from_raw_header() -> None:
    capped = normalize_header("x" * 100)
    assert len(capped) == MAX_IDENTIFIER_BYTES
    assert capped[:-9] == "x" * 54 and capped[-9] == "_"
    assert capped != normalize_header("x" * 101)


def test_dedupe_after_cutting_stays_within_limit() -> None:
    raw = ["y" * 100, "y" * 100, "y" * 100]
    names = normalize_headers(raw)
    assert len(set(names)) == 3
    assert all(len(n) <= MAX_IDENTIFIER_BYTES for n in names)
    assert names[1].endswith("_2") and names[2].endswith("_3")


def test_long_table_name_is_capped() -> None:
    from pathlib import Path

    from neatload.models import NeatloadConfig

    cfg = NeatloadConfig(input_path=Path("in.csv"), output=Path("z" * 80 + ".parquet"))
    assert len(cfg.resolved_table_name) == MAX_IDENTIFIER_BYTES
