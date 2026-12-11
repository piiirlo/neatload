"""PostgreSQL dialect."""

from __future__ import annotations

import re

from neatload.ddl.base import DdlContext, Dialect
from neatload.models import ColumnSpec, ColumnType

# From PostgreSQL 17 src/include/parser/kwlist.h. Both categories can't be
# used as a bare column or table name, so names that match get quoted.
# Other keyword categories (e.g. "between", "time") are allowed unquoted.
RESERVED_KEYWORDS = frozenset(
    [
        "all",
        "analyse",
        "analyze",
        "and",
        "any",
        "array",
        "as",
        "asc",
        "asymmetric",
        "both",
        "case",
        "cast",
        "check",
        "collate",
        "column",
        "constraint",
        "create",
        "current_catalog",
        "current_date",
        "current_role",
        "current_time",
        "current_timestamp",
        "current_user",
        "default",
        "deferrable",
        "desc",
        "distinct",
        "do",
        "else",
        "end",
        "except",
        "false",
        "fetch",
        "for",
        "foreign",
        "from",
        "grant",
        "group",
        "having",
        "in",
        "initially",
        "intersect",
        "into",
        "lateral",
        "leading",
        "limit",
        "localtime",
        "localtimestamp",
        "not",
        "null",
        "offset",
        "on",
        "only",
        "or",
        "order",
        "placing",
        "primary",
        "references",
        "returning",
        "select",
        "session_user",
        "some",
        "symmetric",
        "system_user",
        "table",
        "then",
        "to",
        "trailing",
        "true",
        "union",
        "unique",
        "user",
        "using",
        "variadic",
        "when",
        "where",
        "window",
        "with",
    ]
)
TYPE_FUNC_NAME_KEYWORDS = frozenset(
    [
        "authorization",
        "binary",
        "collation",
        "concurrently",
        "cross",
        "current_schema",
        "freeze",
        "full",
        "ilike",
        "inner",
        "is",
        "isnull",
        "join",
        "left",
        "like",
        "natural",
        "notnull",
        "outer",
        "overlaps",
        "right",
        "similar",
        "tablesample",
        "verbose",
    ]
)
_PLAIN = re.compile(r"[a-z_][a-z0-9_]*")


class PostgresDialect(Dialect):
    name = "postgres"

    def map_type(self, column: ColumnSpec) -> str:
        match column.type:
            case ColumnType.integer:
                return "BIGINT"
            case ColumnType.decimal:
                return f"NUMERIC({column.precision},{column.scale})"
            case ColumnType.date:
                return "DATE"
            case ColumnType.timestamp:
                return "TIMESTAMPTZ" if column.timezone_aware else "TIMESTAMP"
            case ColumnType.boolean:
                return "BOOLEAN"
            case ColumnType.string:
                return "TEXT"

    def quote_ident(self, name: str) -> str:
        """Quote only when needed: keywords, or anything but lowercase snake_case."""
        if (
            _PLAIN.fullmatch(name)
            and name not in RESERVED_KEYWORDS
            and name not in TYPE_FUNC_NAME_KEYWORDS
        ):
            return name
        return '"' + name.replace('"', '""') + '"'

    def load_hints(self, table: str, ctx: DdlContext) -> list[str]:
        ident = self.quote_ident(table)
        return [
            "Load hints",
            "Postgres can't read Parquet files natively. The pg_parquet extension",
            "(https://github.com/CrunchyData/pg_parquet) adds Parquet support to COPY:",
            "  CREATE EXTENSION pg_parquet;",
            f"  COPY {ident} FROM '/path/on/db/server/{ctx.parquet_name}' WITH (format 'parquet');",
            "COPY reads the path on the database server, not on your machine. See the",
            "pg_parquet README for installing it and the privileges it needs.",
        ]
