"""Polars expressions that clean each column, built from a TableSchema.

Every expression is lazy and mirrors a pure function in rules.py; the parity
tests in tests/test_clean.py hold the two to the same answers.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

import polars as pl

from neatload.errors import AmbiguityError
from neatload.models import ColumnSpec, ColumnType, DateOrder, DecimalSep, TableSchema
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


def _from_groups(
    text: pl.Expr, pattern: str, build: Callable[[Callable[[str], pl.Expr]], pl.Expr]
) -> pl.Expr:
    """Run the regex once per value and build a result from its groups.

    Reading several fields of one extract_groups() result makes Polars run
    the regex once per read. Here the groups are extracted once and the
    result is computed inside the struct, where pl.field(name) reads a group.
    """
    out = "__neatload_out"
    return (
        text.str.extract_groups(pattern)
        .struct.with_fields(build(pl.field).alias(out))
        .struct.field(out)
    )


def decimal_text_expr(text: pl.Expr, decimal_sep: DecimalSep) -> pl.Expr:
    """Money text -> canonical number text like "-1234.50" (NULL if invalid)."""
    thousands_sep = "." if decimal_sep == "," else ","

    def build(f: Callable[[str], pl.Expr]) -> pl.Expr:
        currencies = pl.sum_horizontal(
            f(f"c{i}").is_not_null().cast(pl.Int8) for i in range(1, 6)
        )
        opened = f("open").is_not_null()
        closed = f("close").is_not_null()
        sign = f("sign")
        valid = (
            f("num").is_not_null()
            & (currencies <= 1)
            & (opened == closed)
            & ~(opened & sign.is_not_null())
        )
        digits = (
            f("num")
            .str.replace_all(thousands_sep, "", literal=True)
            .str.replace(decimal_sep, ".", literal=True)
        )
        negative = opened | (sign == "-")
        signed = pl.when(negative).then(pl.lit("-") + digits).otherwise(digits)
        return pl.when(valid).then(signed)

    return _from_groups(text, _money_pattern(decimal_sep), build)


class DecimalTooWideError(AmbiguityError):
    """A decimal column needs more than 38 digits."""


def resolve_decimal_types(
    data: pl.LazyFrame | Iterable[pl.DataFrame],
    schema: TableSchema,
    null_tokens: Iterable[str],
) -> TableSchema:
    """Set every decimal column's precision and scale from the FULL file.

    The sample only sets the type; a value it never saw could be wider, and a
    narrower Decimal cast rounds. An aggregation finds, per column, the most
    digits before and after the separator over every row (data is the whole
    file as one LazyFrame, or as batches: then it's a running max):
    scale = most fractional digits, precision = integer digits + scale + 4
    headroom, capped at 38. Raises DecimalTooWideError (exit 2) past 38.
    """
    decimals = [c for c in schema.columns if c.type is ColumnType.decimal]
    if not decimals:
        return schema
    tokens = list(null_tokens)
    # Stage it: compute each column's number text once, then its lengths, then
    # aggregate. Repeating the regex-heavy expression inside every aggregation
    # made this 7x slower on a 50 MB file.
    nums = [
        decimal_text_expr(text_expr(c, tokens), c.decimal_sep or ".").alias(f"num_{i}")
        for i, c in enumerate(decimals)
    ]
    lengths = []
    for i in range(len(decimals)):
        num = pl.col(f"num_{i}")
        lengths += [
            num.str.extract(r"^-?([0-9]+)", 1).str.len_chars().alias(f"int_len_{i}"),
            pl.when(num.is_not_null())
            .then(num.str.extract(r"\.([0-9]+)$", 1).str.len_chars().fill_null(0))
            .alias(f"frac_len_{i}"),
        ]
    aggs: list[pl.Expr] = []
    for i in range(len(decimals)):
        num, int_len, frac_len = (
            pl.col(f"{k}_{i}") for k in ("num", "int_len", "frac_len")
        )
        aggs += [
            int_len.max().alias(f"int_{i}"),
            frac_len.max().alias(f"frac_{i}"),
            num.get(int_len.arg_max()).alias(f"int_ex_{i}"),
            num.get(frac_len.arg_max()).alias(f"frac_ex_{i}"),
        ]
    frames = [data] if isinstance(data, pl.LazyFrame) else (b.lazy() for b in data)
    row: dict[str, Any] = {}
    for frame in frames:
        part = frame.select(nums).with_columns(lengths).select(aggs).collect()
        _keep_widest(row, part.row(0, named=True), len(decimals))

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


def _keep_widest(best: dict[str, Any], part: dict[str, Any], columns: int) -> None:
    """Merge one batch's widths into the running max. Strictly greater only,
    so the example kept is the first widest value, as in a whole-file pass."""
    for i in range(columns):
        for kind in ("int", "frac"):
            key, example = f"{kind}_{i}", f"{kind}_ex_{i}"
            if part[key] is not None and (
                best.get(key) is None or part[key] > best[key]
            ):
                best[key], best[example] = part[key], part[example]
            best.setdefault(key, None)
            best.setdefault(example, None)


def decimal_expr(spec: ColumnSpec, null_tokens: Iterable[str]) -> pl.Expr:
    """Typed Decimal value. Call resolve_decimal_types first, so precision and
    scale fit every value in the file and the cast never rounds."""
    return typed_expr(spec, text_expr(spec, null_tokens))


# --- the other types (all built from the cleaned text) --------------------

_BOOLEANS = {
    **dict.fromkeys(["true", "yes", "y", "t", "1"], True),
    **dict.fromkeys(["false", "no", "n", "f", "0"], False),
}


def boolean_expr(text: pl.Expr) -> pl.Expr:
    # 1/0 are fine here: the sniffer only picks boolean for 1/0 next to words.
    return text.str.to_lowercase().replace_strict(
        _BOOLEANS, default=None, return_dtype=pl.Boolean
    )


def integer_expr(text: pl.Expr, decimal_sep: DecimalSep) -> pl.Expr:
    thousands = "," if decimal_sep == "." else "."
    t = re.escape(thousands)
    pattern = rf"^[+-]?(?:0|[1-9][0-9]*|[1-9][0-9]{{0,2}}(?:{t}[0-9]{{3}})+)$"  # no leading zeros
    digits = text.str.replace_all(thousands, "", literal=True).str.strip_prefix("+")
    return pl.when(text.str.contains(pattern)).then(digits.cast(pl.Int64, strict=False))


_MONTHS = {
    m: f"{i:02d}"
    for i, m in enumerate(
        [
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ],
        start=1,
    )
}


def _iso_date(year: pl.Expr, month: pl.Expr, day: pl.Expr) -> pl.Expr:
    # Zero-pad the parts ourselves instead of trusting the parser to be lenient.
    iso = pl.concat_str(
        [year, pl.lit("-"), month.str.zfill(2), pl.lit("-"), day.str.zfill(2)]
    )
    return iso.str.to_date("%Y-%m-%d", strict=False)


def date_expr(text: pl.Expr, order: DateOrder | None) -> pl.Expr:
    """Try every date format and coalesce. Year-last values use the column's
    day/month order; with no order they never parse."""

    def month_number(name: pl.Expr) -> pl.Expr:
        return name.str.to_lowercase().replace_strict(
            _MONTHS, default=None, return_dtype=pl.String
        )

    candidates = []
    for sep in ("-", "/"):  # year first: ISO and %Y/%m/%d
        s = re.escape(sep)
        candidates.append(
            _from_groups(
                text,
                rf"^([0-9]{{4}}){s}([0-9]{{1,2}}){s}([0-9]{{1,2}})$",
                lambda f: _iso_date(f("1"), f("2"), f("3")),
            )
        )
    if order in (DateOrder.mdy, DateOrder.dmy):
        month, day = ("1", "2") if order is DateOrder.mdy else ("2", "1")
        for sep in ("/", "-", "."):  # year last
            s = re.escape(sep)
            candidates.append(
                _from_groups(
                    text,
                    rf"^([0-9]{{1,2}}){s}([0-9]{{1,2}}){s}([0-9]{{4}})$",
                    lambda f: _iso_date(f("3"), f(month), f(day)),
                )
            )
    candidates.append(  # %b %d %Y
        _from_groups(
            text,
            r"^([A-Za-z]{3})\s+([0-9]{1,2})\s+([0-9]{4})$",
            lambda f: _iso_date(f("3"), month_number(f("1")), f("2")),
        )
    )
    candidates.append(  # %d %b %Y
        _from_groups(
            text,
            r"^([0-9]{1,2})\s+([A-Za-z]{3})\s+([0-9]{4})$",
            lambda f: _iso_date(f("3"), month_number(f("2")), f("1")),
        )
    )
    return pl.coalesce(candidates)


_TIMESTAMP = (
    r"^([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})[Tt ]([0-9]{1,2}):([0-9]{2})"
    r"(?::([0-9]{2})(?:\.([0-9]{1,6}))?)?\s*(?:([Zz])|([+-])([0-9]{2})(?::?([0-9]{2}))?)?$"
)


def timestamp_expr(text: pl.Expr, timezone_aware: bool) -> pl.Expr:
    """ISO 8601 timestamps. In an aware column, values with an offset are
    converted to UTC and values without one fail; in a naive column it's the
    other way round (the sniffer made the same split)."""

    def build(f: Callable[[str], pl.Expr]) -> pl.Expr:
        return _timestamp_from_groups(f, timezone_aware)

    return _from_groups(text, _TIMESTAMP, build)


def _timestamp_from_groups(
    f: Callable[[str], pl.Expr], timezone_aware: bool
) -> pl.Expr:
    canonical = pl.concat_str(
        [
            f("1"), pl.lit("-"), f("2").str.zfill(2), pl.lit("-"), f("3").str.zfill(2),
            pl.lit(" "), f("4").str.zfill(2), pl.lit(":"), f("5"), pl.lit(":"),
            f("6").fill_null("00"), pl.lit("."), f("7").fill_null("0").str.pad_end(6, "0"),
        ]
    )  # fmt: skip
    has_offset = f("8").is_not_null() | f("9").is_not_null()
    if not timezone_aware:
        naive = canonical.str.to_datetime(
            "%Y-%m-%d %H:%M:%S%.f", time_unit="us", strict=False
        )
        return pl.when(~has_offset).then(naive)
    offset = (
        pl.when(f("8").is_not_null())
        .then(pl.lit("+00:00"))
        .otherwise(
            pl.concat_str([f("9"), f("10"), pl.lit(":"), f("11").fill_null("00")])
        )
    )
    aware = pl.concat_str([canonical, offset]).str.to_datetime(
        "%Y-%m-%d %H:%M:%S%.f%:z", time_unit="us", time_zone="UTC", strict=False
    )
    return pl.when(has_offset).then(aware)


def typed_expr(spec: ColumnSpec, text: pl.Expr) -> pl.Expr:
    """The column's typed value, from its cleaned text (see text_expr)."""
    match spec.type:
        case ColumnType.string:
            expr = text.str.to_lowercase() if spec.semantic_type == "email" else text
        case ColumnType.boolean:
            expr = boolean_expr(text)
        case ColumnType.integer:
            expr = integer_expr(text, spec.decimal_sep or ".")
        case ColumnType.decimal:
            assert spec.precision is not None and spec.scale is not None, (
                "resolve first"
            )
            num = decimal_text_expr(text, spec.decimal_sep or ".")
            expr = num.cast(pl.Decimal(spec.precision, spec.scale), strict=False)
        case ColumnType.date:
            expr = date_expr(text, spec.date_order)
        case ColumnType.timestamp:
            expr = timestamp_expr(text, bool(spec.timezone_aware))
    return expr.alias(spec.name)


def clean(
    lf: pl.LazyFrame, schema: TableSchema, null_tokens: Iterable[str]
) -> pl.LazyFrame:
    """Every schema column replaced by its typed value; other columns kept."""
    tokens = list(null_tokens)
    return lf.with_columns(typed_expr(c, text_expr(c, tokens)) for c in schema.columns)


# Applied to every column, and reported once rather than per column.
ALWAYS_APPLIED = "whitespace trimmed (non-breaking spaces too), null tokens -> NULL"


def cleanup_exprs(
    spec: ColumnSpec, raw: pl.Expr, text: pl.Expr, typed: pl.Expr
) -> list[tuple[str, pl.Expr]]:
    """(label, flag) pairs: the flag is True where that cleanup changed the value.

    Meant to be summed over the good rows in validate's single pass. The
    checks are cheap literal tests on the cleaned text of values that parsed,
    not another run of the parsing regexes.
    """
    stripped = raw.str.replace_all("\u00a0", " ", literal=True).str.strip_chars()
    parsed = typed.is_not_null()
    flags = [
        ("whitespace trimmed", stripped != raw),
        ("nulls from tokens", text.is_null()),
    ]
    other = "." if spec.decimal_sep == "," else ","
    match spec.type:
        case ColumnType.string if spec.semantic_type == "email":
            flags.append(("lowercased", parsed & (text != text.str.to_lowercase())))
        case ColumnType.integer:
            flags.append(
                (
                    f"thousands '{other}' removed",
                    parsed & text.str.contains(other, literal=True),
                )
            )
        case ColumnType.decimal:
            flags += [
                ("currency removed", parsed & text.str.contains(_CURRENCY)),
                ("(x) -> -x", parsed & text.str.contains("(", literal=True)),
                (
                    f"thousands '{other}' removed",
                    parsed & text.str.contains(other, literal=True),
                ),
            ]
            if spec.decimal_sep == ",":
                flags.append(
                    (
                        "decimal ',' -> '.'",
                        parsed & text.str.contains(",", literal=True),
                    )
                )
        case ColumnType.date:
            iso = text.str.contains(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
            flags.append(("reformatted to ISO", parsed & ~iso))
        case ColumnType.timestamp if spec.timezone_aware:
            flags.append(("converted to UTC", parsed))
    return flags
