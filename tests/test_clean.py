"""Tests for neatload.clean: Polars expressions built from the schema."""

from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from neatload.clean import (
    DecimalTooWideError,
    boolean_expr,
    date_expr,
    decimal_expr,
    decimal_text_expr,
    integer_expr,
    resolve_decimal_types,
    text_expr,
    timestamp_expr,
    typed_expr,
)
from neatload.io import prepass
from neatload.models import (
    ColumnSpec,
    ColumnType,
    DateOrder,
    DecimalSep,
    NeatloadConfig,
    TableSchema,
)
from neatload.rules import (
    NULL_TOKENS,
    parse_bool,
    parse_date,
    parse_decimal,
    parse_int,
    parse_timestamp,
)
from neatload.sniff import sniff


def _config(**kwargs: object) -> NeatloadConfig:
    return NeatloadConfig(input_path=Path("in.csv"), **kwargs)  # type: ignore[arg-type]


def _string_spec(name: str = "v") -> ColumnSpec:
    return ColumnSpec(name=name, original_name=name, type=ColumnType.string)


def _apply(expr: pl.Expr, values: list[str | None]) -> list[object]:
    return (
        pl.DataFrame({"v": values}, schema={"v": pl.String}).select(expr)["v"].to_list()
    )


# --- text -----------------------------------------------------------------


def test_text_expr_strips_nbsp_and_nulls_tokens() -> None:
    values = ["  a \t", "N/A", "  null ", "", "-", "none of them", None]
    got = _apply(text_expr(_string_spec(), NULL_TOKENS), values)
    assert got == ["a", None, None, None, None, "none of them", None]


# --- money parity with rules.parse_decimal --------------------------------

MONEY_CORPUS = [
    "0", "0.50", "-0.75", "$0.99", "(0.25)", "$12.00", "1,234.50", "(45.00)", "$(7.25)",
    "($7.25)", "-$3.50", "$-3.50", "+3", "$1,000,000.99", "100", "€5", "£ 3.10", "$ 19.99",
    "19.99 $", "USD 19.99", "19.99 USD", "usd19.99", "(7.25)$", "(7.25$)", "$ (5)", "-5 $",
    "-$ 5", "1.234,50", "12,00", "0,50", "1.000.000,00", "-45,00", "7,5",
    # must fail
    "1 234.50", "19. 99", "- 3.50", "$$5", "$5$", "$5 USD", "twelve dollars", "(5", "5)",
    "(-5)", "( 5)", "(5 )", "- $5", "( $5)", "1,23.00", "$", "", "00123", "007.50", "$007.50",
    "00,50", "1,234", "1.234", ".5", "5.", "1e5", "٣",
]  # fmt: skip


@pytest.mark.parametrize("decimal_sep", [".", ","])
def test_money_expression_matches_python_rule(decimal_sep: DecimalSep) -> None:
    expr = decimal_text_expr(pl.col("v").str.strip_chars(), decimal_sep).alias("v")
    got = _apply(expr, MONEY_CORPUS)
    for value, text in zip(MONEY_CORPUS, got, strict=True):
        expected = parse_decimal(value, decimal_sep=decimal_sep)
        actual = None if text is None else Decimal(str(text))
        assert actual == expected, f"{value!r} with sep {decimal_sep!r}"


# --- precision and scale from the full file -------------------------------


def _price_file(tmp_path: Path, special: dict[int, str]) -> Path:
    rows = [special.get(i, f"${i % 500}.{i % 100:02d}") for i in range(1, 10_001)]
    lines = ["id,price", *(f'{i},"{v}"' for i, v in enumerate(rows, start=1))]
    path = tmp_path / "prices.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
    return path


SPECIAL = {7_777: "$123,456,789,012.50", 8_888: "0.123456789"}


def test_sample_never_saw_the_special_values(tmp_path: Path) -> None:
    with prepass(_price_file(tmp_path, SPECIAL), sample_rows=50) as result:
        sampled = {row[0] for row in result.sample}
        assert not {str(i) for i in SPECIAL} & sampled
        price = sniff(result.header, result.sample, _config()).schema.column("price")
        assert (price.precision, price.scale) == (9, 2)  # 3 + 2 + 4: too small


def test_full_file_sets_precision_and_scale(tmp_path: Path) -> None:
    with prepass(_price_file(tmp_path, SPECIAL), sample_rows=50) as result:
        schema = sniff(result.header, result.sample, _config()).schema
        schema = resolve_decimal_types(result.scan(), schema, NULL_TOKENS)
    price = schema.column("price")
    # 12 integer digits, 9 fractional digits, + 4 headroom
    assert (price.precision, price.scale) == (25, 9)


def test_large_unsampled_value_loads_and_nothing_is_rounded(tmp_path: Path) -> None:
    path = _price_file(tmp_path, SPECIAL)
    with prepass(path, sample_rows=50) as result:
        schema = sniff(result.header, result.sample, _config()).schema
        schema = resolve_decimal_types(result.scan(), schema, NULL_TOKENS)
        spec = schema.column("price")
        df = result.scan().select(
            "id", "price", decimal_expr(spec, NULL_TOKENS).alias("typed")
        )
        df = df.collect()
    assert df["typed"].null_count() == 0
    typed = dict(zip(df["id"].to_list(), df["typed"].to_list(), strict=True))
    assert typed["7777"] == Decimal("123456789012.50")
    assert typed["8888"] == Decimal("0.123456789")  # not 0.12, not 0.123
    for raw_id, raw, value in df.select("id", "price", "typed").iter_rows():
        assert value == parse_decimal(raw), f"record {raw_id}: {raw!r} became {value}"


def test_precision_capped_at_38(tmp_path: Path) -> None:
    wide = "1" * 33 + ".5"  # 34 digits + 4 headroom = 38
    with prepass(_price_file(tmp_path, {5: wide}), sample_rows=50) as result:
        schema = sniff(result.header, result.sample, _config()).schema
        price = resolve_decimal_types(result.scan(), schema, NULL_TOKENS).column(
            "price"
        )
    assert (price.precision, price.scale) == (38, 2)


def test_more_than_38_digits_is_an_exit_2_error(tmp_path: Path) -> None:
    special = {5: "1" * 30 + ".5", 9: "0." + "1" * 10}  # 30 + 10 = 40 digits
    with prepass(_price_file(tmp_path, special), sample_rows=50) as result:
        schema = sniff(result.header, result.sample, _config()).schema
        with pytest.raises(DecimalTooWideError) as exc:
            resolve_decimal_types(result.scan(), schema, NULL_TOKENS)
    msg = str(exc.value)
    assert exc.value.exit_code == 2
    assert "'price'" in msg and "40 digits" in msg and "1" * 30 in msg and "38" in msg


def test_no_decimal_columns_is_a_no_op() -> None:
    schema = TableSchema(columns=[_string_spec("a")])
    assert (
        resolve_decimal_types(pl.LazyFrame({"a": ["x"]}), schema, NULL_TOKENS) is schema
    )


# --- parity: every type ---------------------------------------------------

BOOL_CORPUS = [
    "yes",
    "No",
    "Y",
    "n",
    "TRUE",
    "false",
    "t",
    "F",
    "1",
    "0",
    "yess",
    "2",
    "maybe",
]
INT_CORPUS = [
    "0", "42", "-7", "+3", "1,234", "1,234,567", "1.234", "02134", "-007", "12.5", "1,23",
    "12,34,567", "1 234", "- 5", "abc", "",
]  # fmt: skip
DATE_CORPUS = [
    "2024-01-15", "2024-1-5", "2024/03/09", "1/5/2024", "03/22/2024", "22/03/2024", "5-1-2024",
    "12-11-2026", "1.13.2026", "13.1.2026", "Jan 5 2024", "5 jan 2024", "5 Foo 2024",
    "2024-13-45", "2024-02-30", "2024-02-29", "2023-02-29", "TBD", "1/5/24", "01/02-2024",
    "2024-01-15T10:00", "31/04/2024",
]  # fmt: skip
TS_CORPUS = [
    "2024-01-15T10:30:00", "2024-01-15 10:30", "2024-1-5 7:05:09.5", "2024-01-15T10:30:00Z",
    "2024-01-15T12:30:00+02:00", "2024-01-15T05:30:00-0500", "2024-01-15T10:30+05",
    "2024-01-15 10:30:00.123456z", "2024-01-15", "2024-01-15T25:00", "2024-02-30 10:00",
    "10:30", "2024-01-15T10:00+25:00", "2024-01-15T10:00+01:99", "2024-01-15T10:61",
]  # fmt: skip


def test_boolean_parity() -> None:
    got = _apply(boolean_expr(pl.col("v")).alias("v"), BOOL_CORPUS)
    assert got == [parse_bool(v, allow_numeric=True) for v in BOOL_CORPUS]


@pytest.mark.parametrize("decimal_sep", [".", ","])
def test_integer_parity(decimal_sep: DecimalSep) -> None:
    thousands = "," if decimal_sep == "." else "."
    got = _apply(integer_expr(pl.col("v"), decimal_sep).alias("v"), INT_CORPUS)
    assert got == [parse_int(v, thousands_sep=thousands) for v in INT_CORPUS]


def test_integer_overflow_fails_instead_of_wrapping() -> None:
    assert _apply(integer_expr(pl.col("v"), ".").alias("v"), ["9" * 20]) == [None]


@pytest.mark.parametrize("order", [DateOrder.mdy, DateOrder.dmy, None])
def test_date_parity(order: DateOrder | None) -> None:
    got = _apply(date_expr(pl.col("v"), order).alias("v"), DATE_CORPUS)
    for value, actual in zip(DATE_CORPUS, got, strict=True):
        assert actual == parse_date(value, order), f"{value!r} with order {order}"


@pytest.mark.parametrize("aware", [True, False])
def test_timestamp_parity(aware: bool) -> None:
    # Compare as naive UTC: turning UTC values into Python objects needs tzdata.
    expr = timestamp_expr(pl.col("v"), aware).dt.replace_time_zone(None).alias("v")
    got = _apply(expr, TS_CORPUS)
    for value, actual in zip(TS_CORPUS, got, strict=True):
        parsed = parse_timestamp(value)
        expected = None
        if parsed is not None and parsed[1] is aware:
            expected = parsed[0].replace(tzinfo=None)
        assert actual == expected, (
            f"{value!r} in a {'aware' if aware else 'naive'} column"
        )


def test_aware_column_dtype_is_utc() -> None:
    df = pl.DataFrame({"v": ["2024-01-15T12:30:00+02:00"]})
    assert df.select(timestamp_expr(pl.col("v"), True)).dtypes == [
        pl.Datetime("us", "UTC")
    ]


def test_email_columns_are_lowercased_and_others_are_not() -> None:
    email = ColumnSpec(
        name="v", original_name="v", type=ColumnType.string, semantic_type="email"
    )
    values = ["  Bob@Example.COM ", "N/A"]
    assert _apply(typed_expr(email, text_expr(email, NULL_TOKENS)), values) == [
        "bob@example.com",
        None,
    ]
    plain = _string_spec()
    assert _apply(typed_expr(plain, text_expr(plain, NULL_TOKENS)), values) == [
        "Bob@Example.COM",
        None,
    ]
