"""Unit tests for neatload.models: the Pydantic config and schema contract."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from neatload.models import (
    ColumnSpec,
    ColumnType,
    DateOrder,
    NearMissWarning,
    NeatloadConfig,
    RunReport,
    TableSchema,
)


def _schema() -> TableSchema:
    return TableSchema(
        columns=[
            ColumnSpec(
                name="order_id", original_name="Order ID", type=ColumnType.integer
            ),
            ColumnSpec(
                name="price",
                original_name="Price ($)",
                type=ColumnType.decimal,
                precision=10,
                scale=2,
                decimal_sep=".",
            ),
            ColumnSpec(
                name="order_date",
                original_name=" Order Date ",
                type=ColumnType.date,
                date_order=DateOrder.mdy,
            ),
        ]
    )


# --- ColumnSpec / TableSchema ---------------------------------------------


def test_schema_lookup_and_header_map() -> None:
    schema = _schema()
    assert schema.column("price").scale == 2
    assert schema.header_map() == [
        ("Order ID", "order_id"),
        ("Price ($)", "price"),
        (" Order Date ", "order_date"),
    ]


def test_schema_rejects_duplicate_names() -> None:
    col = ColumnSpec(name="a", original_name="a", type=ColumnType.string)
    with pytest.raises(ValidationError, match="duplicate"):
        TableSchema(columns=[col, col])


def test_unknown_column_lookup_names_column() -> None:
    with pytest.raises(KeyError, match="nope"):
        _schema().column("nope")


def test_decimal_needs_precision_and_scale() -> None:
    with pytest.raises(ValidationError, match="precision"):
        ColumnSpec(name="p", original_name="p", type=ColumnType.decimal)


@pytest.mark.parametrize(("precision", "scale"), [(39, 2), (2, 3), (0, 0)])
def test_decimal_precision_bounds(precision: int, scale: int) -> None:
    with pytest.raises(ValidationError):
        ColumnSpec(
            name="p",
            original_name="p",
            type=ColumnType.decimal,
            precision=precision,
            scale=scale,
        )


def test_precision_only_for_decimals() -> None:
    with pytest.raises(ValidationError, match="decimal"):
        ColumnSpec(
            name="q", original_name="q", type=ColumnType.integer, precision=5, scale=0
        )


def test_email_semantic_only_for_strings() -> None:
    ColumnSpec(
        name="e", original_name="e", type=ColumnType.string, semantic_type="email"
    )
    with pytest.raises(ValidationError, match="string"):
        ColumnSpec(
            name="e", original_name="e", type=ColumnType.integer, semantic_type="email"
        )


def test_timezone_flag_only_for_timestamps() -> None:
    ColumnSpec(
        name="t", original_name="t", type=ColumnType.timestamp, timezone_aware=True
    )
    with pytest.raises(ValidationError, match="timestamp"):
        ColumnSpec(
            name="t", original_name="t", type=ColumnType.date, timezone_aware=True
        )


def test_schema_round_trips_through_json() -> None:
    schema = _schema()
    assert TableSchema.model_validate_json(schema.model_dump_json()) == schema


# --- NeatloadConfig -------------------------------------------------------


def test_config_defaults_match_claude_md() -> None:
    cfg = NeatloadConfig(input_path=Path("orders_raw.csv"))
    assert cfg.sample_rows == 10_000
    assert cfg.min_match == 0.98
    assert cfg.max_reject_rate == 0.01
    assert cfg.date_order is DateOrder.auto
    assert cfg.decimal_sep == "auto"
    assert cfg.sql_dialect == "postgres"
    assert cfg.strict_types is False
    assert "n/a" in cfg.null_tokens


def test_config_derived_paths() -> None:
    cfg = NeatloadConfig(input_path=Path("drops") / "orders_raw.csv")
    assert cfg.output_path == Path("drops") / "orders_raw.parquet"
    assert cfg.rejects_path == Path("drops") / "orders_raw_rejects.csv"
    assert cfg.ddl_path == Path("drops") / "orders_raw.sql"
    assert cfg.resolved_table_name == "orders_raw"

    cfg = NeatloadConfig(
        input_path=Path("in.csv"), output=Path("out") / "Clean Orders.parquet"
    )
    assert cfg.rejects_path == Path("out") / "Clean Orders_rejects.csv"
    assert cfg.resolved_table_name == "clean_orders"


def test_config_null_tokens_are_lowercased() -> None:
    cfg = NeatloadConfig(input_path=Path("x.csv"), null_tokens=["MISSING", " NA "])
    assert cfg.null_tokens == frozenset({"missing", "na"})


@pytest.mark.parametrize(
    "bad",
    [
        {"sample_rows": 0},
        {"min_match": 0.0},
        {"min_match": 1.5},
        {"max_reject_rate": -0.1},
        {"decimal_sep": ";"},
        {"sql_dialect": "oracle"},
    ],
)
def test_config_rejects_bad_values(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        NeatloadConfig(input_path=Path("x.csv"), **bad)


# --- RunReport ------------------------------------------------------------


def _warning() -> NearMissWarning:
    return NearMissWarning(
        column="event_date",
        almost_type=ColumnType.date,
        match_rate=0.9,
        examples=["TBD", "2024-02-30"],
    )


def test_near_miss_message_names_everything() -> None:
    msg = _warning().message
    for part in ("event_date", "date", "90.0%", "'TBD'", "'2024-02-30'", "string"):
        assert part in msg


def test_near_miss_keeps_at_most_three_examples() -> None:
    with pytest.raises(ValidationError):
        NearMissWarning(
            column="c",
            almost_type=ColumnType.date,
            match_rate=0.85,
            examples=list("abcd"),
        )


def _report(rejected: int, warnings: list[NearMissWarning] | None = None) -> RunReport:
    return RunReport(
        input_path=Path("in.csv"),
        output_path=Path("in.parquet"),
        rows_read=400,
        rows_written=400 - rejected,
        rows_rejected=rejected,
        schema=_schema(),
        warnings=warnings or [],
    )


def test_report_starts_with_no_warnings() -> None:
    assert _report(0).warnings == []


def test_report_counts_must_add_up() -> None:
    with pytest.raises(ValidationError, match="rows_read"):
        RunReport(
            input_path=Path("in.csv"),
            output_path=Path("in.parquet"),
            rows_read=10,
            rows_written=5,
            rows_rejected=1,
            schema=_schema(),
        )


@pytest.mark.parametrize(
    ("rejected", "warnings", "strict", "code"),
    [
        (3, False, False, 0),  # 0.75% <= 1%
        (5, False, False, 1),  # 1.25% > 1%
        (0, True, False, 0),  # warnings alone are fine
        (0, True, True, 2),  # --strict-types
        (5, True, True, 2),  # needs-a-human beats reject rate
    ],
)
def test_report_exit_code(
    rejected: int, warnings: bool, strict: bool, code: int
) -> None:
    report = _report(rejected, [_warning()] if warnings else None)
    assert report.exit_code(max_reject_rate=0.01, strict_types=strict) == code
