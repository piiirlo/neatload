"""Polars expressions that clean each column, built from a TableSchema.

Every expression is lazy and mirrors a pure function in rules.py; the parity
tests in tests/test_clean.py hold the two to the same answers.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import polars as pl

from neatload.errors import AmbiguityError
from neatload.models import ColumnSpec, ColumnType, DecimalSep, TableSchema
from neatload.rules import CURRENCY_CODES, CURRENCY_SYMBOLS

MAX_DECIMAL_DIGITS = 38
DECIMAL_HEADROOM = 4

# --- text: NBSP, strip, null tokens ---------------------------------------


def text_expr(spec: ColumnSpec, null_tokens: Iterable[str]) -> pl.Expr:
    """The column as cleaned text: NBSP -> space, stripped, null tokens -> NULL.

    This is the value "before the cast": validate.py counts a value as failed
    when this is non-null and the typed value is null.
    """
    s = pl.col(spec.name).str.replace_all(" ", " ", literal=True).str.strip_chars()
    is_token = s.str.to_lowercase().is_in(sorted(null_tokens))
    return pl.when(is_token).then(None).otherwise(s).alias(spec.name)


# --- decimals / money -----------------------------------------------------

_CURRENCY = (
    rf"(?:[{re.escape(CURRENCY_SYMBOLS)}]|(?i:{'|'.join(sorted(CURRENCY_CODES))}))"
)


def _number_pattern(decimal_sep: DecimalSep) -> str:
    t = re.escape("." if decimal_sep == "," else ",")
    d = re.escape(decimal_sep)
    # [0-9], not \d: Polars' regex \d also matches non-ASCII digits.
    return rf"(?:0|[1-9][0-9]*|[1-9][0-9]{{0,2}}(?:{t}[0-9]{{3}})+)(?:{d}[0-9]+)?"


def _money_pattern(decimal_sep: DecimalSep) -> str:
    """Every place a currency, parenthesis or sign may sit around the number.

    The pattern alone is too loose (it allows two currencies, or one
    parenthesis); decimal_text_expr adds the rules rules.parse_decimal has:
    at most one currency, both parentheses or none, never parentheses and a
    sign together. Whitespace is only allowed next to a currency.
    """
    c, num = _CURRENCY, _number_pattern(decimal_sep)
    return (
        rf"^(?:(?P<c1>{c})\s*)?(?P<open>\()?(?:(?P<c2>{c})\s*)?(?P<sign>[+-])?"
        rf"(?:(?P<c3>{c})\s*)?(?P<num>{num})(?:\s*(?P<c4>{c}))?(?P<close>\))?"
        rf"(?:\s*(?P<c5>{c}))?$"
    )


def decimal_text_expr(text: pl.Expr, decimal_sep: DecimalSep) -> pl.Expr:
    """Money text -> canonical number text like "-1234.50" (NULL if invalid)."""
    g = text.str.extract_groups(_money_pattern(decimal_sep))
    currencies = pl.sum_horizontal(
        g.struct.field(f"c{i}").is_not_null().cast(pl.Int8) for i in range(1, 6)
    )
    opened = g.struct.field("open").is_not_null()
    closed = g.struct.field("close").is_not_null()
    sign = g.struct.field("sign")
    valid = (
        g.struct.field("num").is_not_null()
        & (currencies <= 1)
        & (opened == closed)
        & ~(opened & sign.is_not_null())
    )
    thousands_sep = "." if decimal_sep == "," else ","
    digits = (
        g.struct.field("num")
        .str.replace_all(thousands_sep, "", literal=True)
        .str.replace(decimal_sep, ".", literal=True)
    )
    negative = opened | (sign == "-")
    signed = pl.when(negative).then(pl.lit("-") + digits).otherwise(digits)
    return pl.when(valid).then(signed)


class DecimalTooWideError(AmbiguityError):
    """A decimal column needs more than 38 digits."""


def resolve_decimal_types(
    lf: pl.LazyFrame, schema: TableSchema, null_tokens: Iterable[str]
) -> TableSchema:
    """Set every decimal column's precision and scale from the FULL file.

    The sample only sets the type; a value it never saw could be wider, and a
    narrower Decimal cast rounds. One lazy aggregation finds, per column, the
    most digits before and after the separator over every row:
    scale = most fractional digits, precision = integer digits + scale + 4
    headroom, capped at 38. Raises DecimalTooWideError (exit 2) past 38.
    """
    decimals = [c for c in schema.columns if c.type is ColumnType.decimal]
    if not decimals:
        return schema
    tokens = list(null_tokens)
    aggs: list[pl.Expr] = []
    for i, col in enumerate(decimals):
        num = decimal_text_expr(text_expr(col, tokens), col.decimal_sep or ".")
        int_len = num.str.extract(r"^-?([0-9]+)", 1).str.len_chars()
        frac_len = pl.when(num.is_not_null()).then(
            num.str.extract(r"\.([0-9]+)$", 1).str.len_chars().fill_null(0)
        )
        aggs += [
            int_len.max().alias(f"int_{i}"),
            frac_len.max().alias(f"frac_{i}"),
            num.get(int_len.arg_max()).alias(f"int_ex_{i}"),
            num.get(frac_len.arg_max()).alias(f"frac_ex_{i}"),
        ]
    row = lf.select(aggs).collect().row(0, named=True)

    updated: dict[str, ColumnSpec] = {}
    for i, col in enumerate(decimals):
        int_digits, scale = row[f"int_{i}"] or 1, row[f"frac_{i}"] or 0
        if int_digits + scale > MAX_DECIMAL_DIGITS:
            raise DecimalTooWideError(
                f"Column {col.name!r} needs {int_digits + scale} digits: up to {int_digits} "
                f"before the decimal point (e.g. {row[f'int_ex_{i}']!r}) and up to {scale} "
                f"after it (e.g. {row[f'frac_ex_{i}']!r}). A Decimal holds at most "
                f"{MAX_DECIMAL_DIGITS}. Check the source for corrupted values (IDs or "
                "numbers run together), fix them upstream and rerun."
            )
        precision = min(MAX_DECIMAL_DIGITS, int_digits + scale + DECIMAL_HEADROOM)
        updated[col.name] = col.model_copy(
            update={"precision": precision, "scale": scale}
        )
    return TableSchema(columns=[updated.get(c.name, c) for c in schema.columns])


def decimal_expr(spec: ColumnSpec, null_tokens: Iterable[str]) -> pl.Expr:
    """Typed Decimal value. Call resolve_decimal_types first, so precision and
    scale fit every value in the file and the cast never rounds."""
    assert spec.precision is not None and spec.scale is not None
    num = decimal_text_expr(text_expr(spec, null_tokens), spec.decimal_sep or ".")
    return num.cast(pl.Decimal(spec.precision, spec.scale), strict=False)
