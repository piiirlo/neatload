"""Value-level cleaning rules: null tokens, header names, and parsers.

Everything here is a small pure function on Python values, so the sniffer
can run it over a sample and tests can pin down every edge case. Parsers
return None when a value doesn't fit; they never guess.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal

from neatload.errors import AmbiguityError
from neatload.models import DEFAULT_NULL_TOKENS, DateOrder, DecimalSep

NULL_TOKENS: frozenset[str] = DEFAULT_NULL_TOKENS

# A column that misses --min-match for a type but reaches this rate gets a
# near-miss warning (see CLAUDE.md).
NEAR_MISS_MIN_MATCH = 0.80

MAX_EXAMPLES = 3


# --- whitespace and nulls -------------------------------------------------


def clean_text(value: str) -> str:
    """Replace non-breaking spaces with normal ones, then strip."""
    return value.replace(" ", " ").strip()


def is_null(value: str | None, tokens: Iterable[str] = NULL_TOKENS) -> bool:
    """True if value is a null token (case-insensitive, after clean_text)."""
    if value is None:
        return True
    return clean_text(value).lower() in tokens


# --- headers --------------------------------------------------------------


# Postgres keeps at most 63 bytes of an identifier (NAMEDATALEN - 1) and
# silently cuts the rest, so two long names could collide in the database.
MAX_IDENTIFIER_BYTES = 63
_HASH_CHARS = 8


def _cap(name: str, raw: str) -> str:
    """Cut a too-long name to a readable prefix + "_" + a hash of the raw header."""
    if len(name.encode("utf-8")) <= MAX_IDENTIFIER_BYTES:
        return name
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:_HASH_CHARS]
    prefix = name[: MAX_IDENTIFIER_BYTES - _HASH_CHARS - 1].rstrip("_")
    return f"{prefix}_{digest}"


def normalize_header(name: str) -> str:
    """Strip, ASCII-fold, split camelCase, lowercase, snake_case, drop junk,
    cap at 63 bytes (with a hash suffix when cut).

    May return "" (e.g. for "($)"); normalize_headers fills those in.
    """
    s = clean_text(name.replace("﻿", ""))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)  # customerEmail, OrderID
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)  # HTTPServer
    return _cap(re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_"), name)


def normalize_headers(names: Sequence[str]) -> list[str]:
    """Normalize every header, name empty ones by position, dedupe as x, x_2, x_3."""
    used: set[str] = set()
    result: list[str] = []
    for position, raw in enumerate(names, start=1):
        base = normalize_header(raw) or f"column_{position}"
        name, n = base, 2
        while name in used:  # the suffix must still fit in 63 bytes
            suffix = f"_{n}"
            name, n = base[: MAX_IDENTIFIER_BYTES - len(suffix)] + suffix, n + 1
        used.add(name)
        result.append(name)
    return result


# --- emails ---------------------------------------------------------------

EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")


def is_email(value: str) -> bool:
    """Simple shape check: something@domain.tld, no spaces."""
    return EMAIL_RE.fullmatch(clean_text(value)) is not None


# --- booleans -------------------------------------------------------------

_TRUE = frozenset({"true", "yes", "y", "t"})
_FALSE = frozenset({"false", "no", "n", "f"})


def parse_bool(value: str, *, allow_numeric: bool = False) -> bool | None:
    """yes/no, y/n, true/false, t/f (any case). 1/0 only with allow_numeric:
    the sniffer allows it only when a column holds nothing but 1/0."""
    s = clean_text(value).lower()
    if s in _TRUE or (allow_numeric and s == "1"):
        return True
    if s in _FALSE or (allow_numeric and s == "0"):
        return False
    return None


# --- integers -------------------------------------------------------------


def _int_pattern(thousands_sep: str) -> re.Pattern[str]:
    t = re.escape(thousands_sep)
    # A leading zero (other than "0" itself) means an ID or zip: not a number.
    return re.compile(rf"(?:0|[1-9]\d*|[1-9]\d{{0,2}}(?:{t}\d{{3}})+)")


_INT_PATTERNS = {sep: _int_pattern(sep) for sep in (",", ".")}


def parse_int(value: str, *, thousands_sep: str = ",") -> int | None:
    """Optional sign, optional thousands separators. Leading zeros -> None."""
    s = clean_text(value)
    sign, digits = (s[0], s[1:]) if s.startswith(("+", "-")) else ("", s)
    if not _INT_PATTERNS[thousands_sep].fullmatch(digits):
        return None
    return int(sign + digits.replace(thousands_sep, ""))


# --- money / decimals -----------------------------------------------------

CURRENCY_SYMBOLS = "$€£¥"
CURRENCY_CODES = frozenset(
    {"USD", "EUR", "GBP", "JPY", "CAD", "AUD", "NZD", "CHF", "CNY", "SEK", "NOK", "DKK"}
)
_CURRENCY = (
    rf"(?:[{re.escape(CURRENCY_SYMBOLS)}]|(?i:{'|'.join(sorted(CURRENCY_CODES))}))"
)
_LEADING_CURRENCY = re.compile(rf"^{_CURRENCY}\s*")
_TRAILING_CURRENCY = re.compile(rf"\s*{_CURRENCY}$")


def _strip_currency(s: str) -> tuple[str, bool]:
    """Remove one currency symbol/code (and the whitespace next to it)."""
    if m := _LEADING_CURRENCY.match(s):
        return s[m.end() :], True
    if m := _TRAILING_CURRENCY.search(s):
        return s[: m.start()], True
    return s, False


def _money_core(value: str) -> tuple[bool, str] | None:
    """Split a money value into (negative, bare number text).

    Handles $12, 12 $, USD 12, (12), $(12), ($12), -$12. The bare number is
    not validated here; whitespace inside it is left in so it fails later.
    Returns None for a double sign such as (-5).
    """
    s, had_currency = _strip_currency(clean_text(value))
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1]
        if not had_currency:
            s, had_currency = _strip_currency(s)
    if s.startswith(("+", "-")):
        if negative:
            return None
        negative, s = s[0] == "-", s[1:]
        if not had_currency:
            s, had_currency = _strip_currency(s)
    return negative, s


def _decimal_pattern(decimal_sep: DecimalSep) -> re.Pattern[str]:
    t = re.escape("." if decimal_sep == "," else ",")
    d = re.escape(decimal_sep)
    return re.compile(rf"(?:0|[1-9]\d*|[1-9]\d{{0,2}}(?:{t}\d{{3}})+)(?:{d}\d+)?")


_DECIMAL_PATTERNS = {sep: _decimal_pattern(sep) for sep in (".", ",")}


def parse_decimal(value: str, *, decimal_sep: DecimalSep = ".") -> Decimal | None:
    """Parse money/decimal text into an exact Decimal, keeping its scale.

    Strips one currency symbol or code (whitespace either side allowed),
    thousands separators, and reads (45.00) as -45.00. Whitespace inside the
    number and leading zeros (other than 0.x) give None.
    """
    parts = _money_core(value)
    if parts is None:
        return None
    negative, core = parts
    if not _DECIMAL_PATTERNS[decimal_sep].fullmatch(core):
        return None
    thousands_sep = "." if decimal_sep == "," else ","
    digits = core.replace(thousands_sep, "").replace(decimal_sep, ".")
    return Decimal(("-" if negative else "") + digits)


def _examples(values: Iterable[str]) -> str:
    return ", ".join(repr(v) for v in list(values)[:MAX_EXAMPLES])


class AmbiguousDecimalSepError(AmbiguityError):
    """Can't tell from the data whether ',' or '.' is the decimal separator."""


_NUMBERISH = re.compile(r"[\d.,]+")
_GROUPED_ONCE = {
    ",": re.compile(r"[1-9]\d{0,2},\d{3}"),
    ".": re.compile(r"[1-9]\d{0,2}\.\d{3}"),
}


def detect_decimal_sep(values: Iterable[str], column: str) -> DecimalSep:
    """Decide the decimal separator for one column (auto mode).

    Evidence per value: with both separators, the last one is the decimal
    separator; a separator used twice is the thousands one; a single
    separator not followed by exactly 3 digits is the decimal one. Values like
    1,234 prove nothing. Raises AmbiguousDecimalSepError if the column only
    has unprovable values, or proof for both sides.
    """
    proof: dict[str, list[str]] = {".": [], ",": []}
    unprovable: list[str] = []
    for value in values:
        if is_null(value):
            continue
        parts = _money_core(value)
        if parts is None or not _NUMBERISH.fullmatch(core := parts[1]):
            continue
        dots, commas = core.count("."), core.count(",")
        if dots and commas:
            sep = "." if core.rfind(".") > core.rfind(",") else ","
        elif commas or dots:
            used = "," if commas else "."
            other = "." if used == "," else ","
            if core.count(used) > 1:
                sep = other
            elif _GROUPED_ONCE[used].fullmatch(core):
                unprovable.append(clean_text(value))
                continue
            else:
                sep = used
        else:
            continue
        proof[sep].append(clean_text(value))

    if proof["."] and proof[","]:
        raise AmbiguousDecimalSepError(
            f"Column {column!r} mixes decimal styles: {_examples(proof['.'])} use '.' "
            f"but {_examples(proof[','])} use ','. Fix the source file, or pass "
            "--decimal-sep . or --decimal-sep , (values that don't fit go to rejects)."
        )
    if proof[","]:
        return ","
    if proof["."] or not unprovable:
        return "."
    raise AmbiguousDecimalSepError(
        f"Column {column!r}: can't tell whether ',' is a thousands or decimal "
        f"separator in values like {_examples(unprovable)}. Rerun with "
        "--decimal-sep . (1,234 = one thousand two hundred thirty-four) or "
        "--decimal-sep , (1,234 = one point two three four)."
    )


def decimal_precision_scale(values: Iterable[Decimal]) -> tuple[int, int]:
    """(precision, scale) for a column: scale = most digits after the
    separator, precision = most total digits + 4 headroom, capped at 38."""
    max_int_digits = max_scale = 0
    for d in values:
        _, digits, exponent = d.as_tuple()
        assert isinstance(exponent, int), f"not a finite decimal: {d}"
        max_scale = max(max_scale, -exponent)
        max_int_digits = max(max_int_digits, len(digits) + exponent)
    precision = min(38, max_int_digits + max_scale + 4)
    return precision, min(max_scale, precision)


# --- dates ----------------------------------------------------------------

_MONTHS = {
    m: i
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
# Parts are \d{1,2}, so unpadded dates parse without relying on a lenient parser.
_YMD = re.compile(r"(\d{4})([-/])(\d{1,2})\2(\d{1,2})")  # ISO and %Y/%m/%d
# Year last with / - or . (one separator per value): day/month order is decided
# per column by decide_date_order, never per value.
_YEAR_LAST = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4})")
_MON_D_Y = re.compile(r"([A-Za-z]{3})\s+(\d{1,2})\s+(\d{4})")  # %b %d %Y
_D_MON_Y = re.compile(r"(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4})")  # %d %b %Y


def _make_date(year: int, month: int | None, day: int) -> date | None:
    if month is None:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(value: str, order: DateOrder | None) -> date | None:
    """Parse one date. order applies to year-last values (dd/dd/yyyy,
    dd-dd-yyyy, dd.dd.yyyy) and must be mdy or dmy; otherwise those return
    None. Year-first values (ISO, yyyy/mm/dd) ignore order."""
    s = clean_text(value)
    if m := _YMD.fullmatch(s):
        return _make_date(int(m[1]), int(m[3]), int(m[4]))
    if m := _YEAR_LAST.fullmatch(s):
        a, b, year = int(m[1]), int(m[3]), int(m[4])
        if order is DateOrder.mdy:
            return _make_date(year, a, b)
        if order is DateOrder.dmy:
            return _make_date(year, b, a)
        return None
    if m := _MON_D_Y.fullmatch(s):
        return _make_date(int(m[3]), _MONTHS.get(m[1].lower()), int(m[2]))
    if m := _D_MON_Y.fullmatch(s):
        return _make_date(int(m[3]), _MONTHS.get(m[2].lower()), int(m[1]))
    return None


class AmbiguousDateOrderError(AmbiguityError):
    """Every year-last date in the column fits both day-first and month-first."""


class ConflictingDateOrderError(AmbiguityError):
    """The column has proof of day-first and of month-first year-last dates."""


def decide_date_order(
    values: Iterable[str], column: str, requested: DateOrder = DateOrder.auto
) -> DateOrder | None:
    """Pick the day/month order for a column's year-last values (/ - or .).

    An explicit --date-order wins. In auto mode: a first part > 12 proves
    day-first, a second part > 12 proves month-first. Both is a conflict;
    neither is ambiguous. Returns None if the column has no year-last dates.
    """
    if requested is not DateOrder.auto:
        return requested
    year_last: list[str] = []
    day_first: list[str] = []
    month_first: list[str] = []
    for value in values:
        s = clean_text(value)
        if not (m := _YEAR_LAST.fullmatch(s)):
            continue
        year_last.append(s)
        if int(m[1]) > 12:
            day_first.append(s)
        if int(m[3]) > 12:
            month_first.append(s)

    if day_first and month_first:
        raise ConflictingDateOrderError(
            f"Column {column!r} has day-first dates like {_examples(day_first)} and "
            f"month-first dates like {_examples(month_first)}, so no single order fits. "
            "Fix the source file, or pass --date-order dmy or --date-order mdy "
            "(values that don't fit go to rejects)."
        )
    if day_first:
        return DateOrder.dmy
    if month_first:
        return DateOrder.mdy
    if year_last:
        raise AmbiguousDateOrderError(
            f"Column {column!r}: can't tell day from month, every date has both "
            f"parts <= 12 (e.g. {_examples(year_last)}). Rerun with --date-order mdy "
            "(01/02/2024 = Jan 2) or --date-order dmy (01/02/2024 = 1 Feb)."
        )
    return None


# --- timestamps -----------------------------------------------------------

_TIMESTAMP = re.compile(
    r"(\d{4})-(\d{1,2})-(\d{1,2})[Tt ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?"
    r"\s*([Zz]|[+-]\d{2}(?::?\d{2})?)?"
)


def parse_timestamp(value: str) -> tuple[datetime, bool] | None:
    """ISO 8601 date + time, T or space, optional timezone.

    Returns (timestamp, timezone_aware). Aware values are converted to UTC;
    naive ones stay naive. A date without a time is not a timestamp.
    """
    m = _TIMESTAMP.fullmatch(clean_text(value))
    if not m:
        return None
    year, month, day, hour, minute = (int(m[i]) for i in range(1, 6))
    second = int(m[6] or 0)
    micro = int((m[7] or "0").ljust(6, "0"))
    tz: timezone | None = None
    try:
        if offset := m[8]:
            if offset in "Zz":
                tz = UTC
            else:
                sign = -1 if offset[0] == "-" else 1
                digits = offset[1:].replace(":", "")
                hours, minutes = int(digits[:2]), int(digits[2:] or 0)
                if minutes > 59:
                    return None
                tz = timezone(sign * timedelta(hours=hours, minutes=minutes))
        ts = datetime(year, month, day, hour, minute, second, micro, tzinfo=tz)
    except ValueError:  # impossible date/time, or an offset of 24h or more
        return None
    return (ts.astimezone(UTC), True) if tz else (ts, False)
