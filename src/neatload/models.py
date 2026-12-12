"""Pydantic models: run config and the schema contract.

These describe a run; they never validate data rows (that is Polars' job).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_NULL_TOKENS = frozenset(
    {"", "na", "n/a", "null", "none", "nan", "-", "--", "#n/a"}
)


class ColumnType(StrEnum):
    """Inferred column types, in the order the sniffer tries them."""

    boolean = "boolean"
    integer = "integer"
    decimal = "decimal"
    date = "date"
    timestamp = "timestamp"
    string = "string"


class DateOrder(StrEnum):
    """Day/month order. auto means decide per column from the data."""

    auto = "auto"
    mdy = "mdy"
    dmy = "dmy"
    ymd = "ymd"


DecimalSep = Literal[".", ","]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ColumnSpec(_Model):
    """One column of the output: its clean name, type and how to parse it."""

    name: str = Field(min_length=1)
    original_name: str
    type: ColumnType
    nullable: bool = True
    semantic_type: Literal["email"] | None = None
    # decimal only
    precision: int | None = Field(default=None, ge=1, le=38)
    scale: int | None = Field(default=None, ge=0)
    # decimal and integer (for integers the thousands separator is the other one)
    decimal_sep: DecimalSep | None = None
    # date only: the order chosen for year-last dates, if the column has any
    date_order: DateOrder | None = None
    # timestamp only: True = values had a timezone and were converted to UTC
    timezone_aware: bool | None = None

    @model_validator(mode="after")
    def _check_type_fields(self) -> Self:
        is_decimal = self.type is ColumnType.decimal
        if is_decimal and (self.precision is None or self.scale is None):
            raise ValueError(f"column {self.name!r}: decimal needs precision and scale")
        if not is_decimal and (self.precision is not None or self.scale is not None):
            raise ValueError(
                f"column {self.name!r}: precision/scale are only for decimal"
            )
        if is_decimal and self.scale > self.precision:  # type: ignore[operator]
            raise ValueError(
                f"column {self.name!r}: scale {self.scale} > precision {self.precision}"
            )
        if self.semantic_type is not None and self.type is not ColumnType.string:
            raise ValueError(
                f"column {self.name!r}: semantic_type needs a string column"
            )
        if self.timezone_aware is not None and self.type is not ColumnType.timestamp:
            raise ValueError(
                f"column {self.name!r}: timezone_aware is only for timestamp"
            )
        return self


class TableSchema(_Model):
    """The schema contract: ordered columns with unique clean names."""

    columns: list[ColumnSpec]

    @field_validator("columns")
    @classmethod
    def _unique_names(cls, columns: list[ColumnSpec]) -> list[ColumnSpec]:
        seen: set[str] = set()
        for col in columns:
            if col.name in seen:
                raise ValueError(f"duplicate column name {col.name!r}")
            seen.add(col.name)
        return columns

    def column(self, name: str) -> ColumnSpec:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(
            f"no column {name!r}; columns are {[c.name for c in self.columns]}"
        )

    def header_map(self) -> list[tuple[str, str]]:
        """(original, clean) pairs in file order. A list, since raw names can repeat."""
        return [(c.original_name, c.name) for c in self.columns]


class NeatloadConfig(_Model):
    """Everything one run needs, as parsed from the CLI or the library call."""

    input_path: Path
    output: Path | None = None
    sql_dialect: Literal["postgres"] = "postgres"
    table_name: str | None = None
    date_order: DateOrder = DateOrder.auto
    decimal_sep: Literal["auto", ".", ","] = "auto"
    sample_rows: int = Field(default=10_000, gt=0)
    # Rows cleaned and validated at a time: caps memory whatever the file size.
    batch_rows: int = Field(default=25_000, gt=0)
    min_match: float = Field(default=0.98, gt=0.0, le=1.0)
    max_reject_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    rejects: Path | None = None
    strict_types: bool = False
    quiet: bool = False
    overwrite: bool = False
    report_json: Path | None = None
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS

    @field_validator("null_tokens", mode="before")
    @classmethod
    def _lower_tokens(cls, tokens: object) -> object:
        if isinstance(tokens, (list, tuple, set, frozenset)):
            return frozenset(str(t).strip().lower() for t in tokens)
        return tokens

    @property
    def output_path(self) -> Path:
        return self.output or self.input_path.with_suffix(".parquet")

    @property
    def rejects_path(self) -> Path:
        out = self.output_path
        return self.rejects or out.with_name(f"{out.stem}_rejects.csv")

    @property
    def ddl_path(self) -> Path:
        return self.output_path.with_suffix(".sql")

    @property
    def output_paths(self) -> list[Path]:
        """Every file a run may write."""
        paths = [self.output_path, self.rejects_path, self.ddl_path]
        return paths + ([self.report_json] if self.report_json else [])

    @property
    def resolved_table_name(self) -> str:
        from neatload.rules import normalize_header  # rules imports models

        return self.table_name or normalize_header(self.output_path.stem)


class NearMissWarning(_Model):
    """A column that almost fit a stricter type but stays string."""

    column: str
    almost_type: ColumnType
    match_rate: float = Field(ge=0.0, le=1.0)
    examples: list[str] = Field(max_length=3)

    @property
    def message(self) -> str:
        examples = ", ".join(repr(e) for e in self.examples)
        return (
            f"column {self.column!r} kept as string: {self.match_rate:.1%} of sampled values "
            f"are {self.almost_type.value}, below --min-match. Values that didn't match: "
            f"{examples}. Fix them upstream, or pass --strict-types to fail on this."
        )


class RunReport(_Model):
    """What a run did. Printed by report.py at the end."""

    input_path: Path
    output_path: Path
    rows_read: int = Field(ge=0)
    rows_written: int = Field(ge=0)
    rows_rejected: int = Field(ge=0)
    schema_: TableSchema = Field(alias="schema")
    # column -> cleanup label -> how many loaded values it changed (only > 0)
    cleaning: dict[str, dict[str, int]] = Field(default_factory=dict)
    warnings: list[NearMissWarning] = Field(default_factory=list)
    # where rows_rejected came from (the rest are cast failures)
    ragged_rows: int = Field(default=0, ge=0)  # wrong field count
    malformed_rows: int = Field(default=0, ge=0)  # bad quoting
    blank_lines: int = Field(default=0, ge=0)
    encoding: str = "utf-8"
    null_counts: dict[str, int] = Field(default_factory=dict)  # good rows, per column
    rejects_path: Path | None = None  # None when nothing was rejected
    ddl_path: Path | None = None
    table_name: str | None = None
    neatload_version: str | None = None
    generated_at: datetime | None = None
    duration_seconds: float = Field(default=0.0, ge=0.0)
    stage_seconds: dict[str, float] = Field(default_factory=dict)  # wall time per stage
    temp_bytes: int = Field(default=0, ge=0)  # the pre-pass temp copy on disk

    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_by_name=True, validate_by_alias=True
    )

    @model_validator(mode="after")
    def _counts_add_up(self) -> Self:
        if self.rows_written + self.rows_rejected != self.rows_read:
            raise ValueError(
                f"rows_written ({self.rows_written}) + rows_rejected ({self.rows_rejected}) "
                f"!= rows_read ({self.rows_read})"
            )
        return self

    @property
    def cast_failures(self) -> int:
        return self.rows_rejected - self.ragged_rows - self.malformed_rows

    @property
    def reject_rate(self) -> float:
        return self.rows_rejected / self.rows_read if self.rows_read else 0.0

    def exit_code(self, *, max_reject_rate: float, strict_types: bool) -> int:
        """2 if --strict-types and there are warnings, else 1 if too many rejects, else 0."""
        if strict_types and self.warnings:
            return 2
        if self.reject_rate > max_reject_rate:
            return 1
        return 0
