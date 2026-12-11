"""Type inference: turn the pre-pass sample into a TableSchema.

For each column: strip, drop null tokens, then try boolean -> integer ->
decimal -> date -> timestamp and take the first type that at least
--min-match of the non-null values parse as. Otherwise the column is string,
with a near-miss warning if some stricter type reached NEAR_MISS_MIN_MATCH.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from neatload.errors import AmbiguityError
from neatload.models import (
    ColumnSpec,
    ColumnType,
    DateOrder,
    DecimalSep,
    NearMissWarning,
    NeatloadConfig,
    TableSchema,
)
from neatload.rules import (
    MAX_EXAMPLES,
    NEAR_MISS_MIN_MATCH,
    clean_text,
    decide_date_order,
    decimal_precision_scale,
    detect_decimal_sep,
    is_email,
    normalize_headers,
    parse_bool,
    parse_date,
    parse_decimal,
    parse_int,
    parse_timestamp,
)


@dataclass(frozen=True)
class SniffResult:
    schema: TableSchema
    warnings: list[NearMissWarning] = field(default_factory=list)


@dataclass(frozen=True)
class _Attempt:
    """How one candidate type did on a column's non-null values."""

    ok: list[bool]
    spec_fields: dict[str, Any] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return sum(self.ok) / len(self.ok)


def sniff(
    header: Sequence[str], sample: Sequence[Sequence[str]], config: NeatloadConfig
) -> SniffResult:
    """Infer a TableSchema from the sample. Raises AmbiguityError (exit 2)
    when a column needs --date-order or --decimal-sep."""
    columns: list[ColumnSpec] = []
    warnings: list[NearMissWarning] = []
    for i, (raw, name) in enumerate(
        zip(header, normalize_headers(header), strict=True)
    ):
        spec, warning = sniff_column(name, raw, [row[i] for row in sample], config)
        columns.append(spec)
        if warning is not None:
            warnings.append(warning)
    return SniffResult(TableSchema(columns=columns), warnings)


def sniff_column(
    name: str, original_name: str, values: Sequence[str], config: NeatloadConfig
) -> tuple[ColumnSpec, NearMissWarning | None]:
    """Pick one column's type from its sample values."""
    cleaned = (clean_text(v) for v in values)
    non_null = [v for v in cleaned if v.lower() not in config.null_tokens]

    def spec(col_type: ColumnType, **fields: Any) -> ColumnSpec:
        return ColumnSpec(
            name=name, original_name=original_name, type=col_type, **fields
        )

    if not non_null:
        return spec(ColumnType.string), None

    seps: dict[
        str, DecimalSep | None
    ] = {}  # resolved once, only if a numeric type is tried

    def sep() -> DecimalSep | None:
        if "sep" not in seps:
            seps["sep"] = _resolve_decimal_sep(name, non_null, config)
        return seps["sep"]

    attempts: list[tuple[ColumnType, Callable[[], _Attempt]]] = [
        (ColumnType.boolean, lambda: _try_boolean(non_null)),
        (ColumnType.integer, lambda: _try_integer(non_null, sep())),
        (ColumnType.decimal, lambda: _try_decimal(non_null, sep())),
        (
            ColumnType.date,
            lambda: _try_date(non_null, _resolve_date_order(name, non_null, config)),
        ),
        (ColumnType.timestamp, lambda: _try_timestamp(non_null)),
    ]
    near: tuple[ColumnType, _Attempt] | None = None
    for col_type, attempt_fn in attempts:
        attempt = attempt_fn()
        if attempt.rate >= config.min_match:
            return spec(col_type, **attempt.spec_fields), None
        if attempt.rate >= NEAR_MISS_MIN_MATCH and (
            near is None or attempt.rate > near[1].rate
        ):
            near = (col_type, attempt)

    emails = sum(is_email(v) for v in non_null) / len(non_null)
    string = spec(
        ColumnType.string, semantic_type="email" if emails >= config.min_match else None
    )
    if near is None:
        return string, None
    col_type, attempt = near
    misses = [v for v, ok in zip(non_null, attempt.ok, strict=True) if not ok]
    warning = NearMissWarning(
        column=name,
        almost_type=col_type,
        match_rate=attempt.rate,
        examples=list(dict.fromkeys(misses))[:MAX_EXAMPLES],
    )
    return string, warning


# --- resolving per-column settings ----------------------------------------


def _resolve_decimal_sep(
    name: str, values: list[str], config: NeatloadConfig
) -> DecimalSep | None:
    """The column's decimal separator, from the flag or the data.

    If the data can't tell, raise only when the column would be numeric under
    either separator; for a text column the question doesn't matter (None).
    """
    if config.decimal_sep != "auto":
        return config.decimal_sep
    try:
        return detect_decimal_sep(values, name)
    except AmbiguityError:
        best = max(_try_decimal(values, s).rate for s in (".", ","))
        if best >= NEAR_MISS_MIN_MATCH:
            raise
        return None


def _resolve_date_order(
    name: str, values: list[str], config: NeatloadConfig
) -> DateOrder | None:
    """The column's day/month order, from the flag or the data.

    Like the decimal separator: an unclear order only raises when the
    column would be a date under one of the orders.
    """
    try:
        return decide_date_order(values, name, config.date_order)
    except AmbiguityError:
        best = max(_try_date(values, o).rate for o in (DateOrder.mdy, DateOrder.dmy))
        if best >= NEAR_MISS_MIN_MATCH:
            raise
        return None


# --- one attempt per type -------------------------------------------------


def _try_boolean(values: list[str]) -> _Attempt:
    # 1/0 count as booleans only next to real boolean words; a column of
    # nothing but 1/0 is in doubt, so it falls through to integer.
    words = any(parse_bool(v) is not None for v in values)
    return _Attempt([parse_bool(v, allow_numeric=words) is not None for v in values])


def _try_integer(values: list[str], sep: DecimalSep | None) -> _Attempt:
    if sep is None:
        return _Attempt([False] * len(values))
    thousands = "," if sep == "." else "."
    return _Attempt(
        [parse_int(v, thousands_sep=thousands) is not None for v in values],
        {"decimal_sep": sep},
    )


def _try_decimal(values: list[str], sep: DecimalSep | None) -> _Attempt:
    if sep is None:
        return _Attempt([False] * len(values))
    parsed = [parse_decimal(v, decimal_sep=sep) for v in values]
    precision, scale = decimal_precision_scale(d for d in parsed if d is not None)
    return _Attempt(
        [d is not None for d in parsed],
        {"decimal_sep": sep, "precision": precision, "scale": scale},
    )


def _try_date(values: list[str], order: DateOrder | None) -> _Attempt:
    return _Attempt(
        [parse_date(v, order) is not None for v in values], {"date_order": order}
    )


def _try_timestamp(values: list[str]) -> _Attempt:
    # A column is either all timezone-aware or all naive; the minority kind
    # counts as not matching, so a mixed column becomes a near miss.
    parsed = [parse_timestamp(v) for v in values]
    aware = sum(1 for p in parsed if p is not None and p[1])
    naive = sum(1 for p in parsed if p is not None and not p[1])
    kind = aware > naive
    return _Attempt(
        [p is not None and p[1] is kind for p in parsed],
        {"timezone_aware": kind},
    )
