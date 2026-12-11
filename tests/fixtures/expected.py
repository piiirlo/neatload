"""What neatload should make of each fixture in tests/fixtures/data/.

EXPECTED maps file name -> {clean column name -> inferred type}. Clean names
follow the header rule in CLAUDE.md (strip, lowercase, snake_case, drop junk,
dedupe as price, price_2). For files whose raw headers are not already clean,
EXPECTED_HEADER_MAP gives raw -> clean in file order.

Types use the sniff order from CLAUDE.md:
    boolean, integer, decimal, date, timestamp, string
"""

TYPES = ("boolean", "integer", "decimal", "date", "timestamp", "string")

# The null tokens from CLAUDE.md. Matching is case-insensitive after strip
# (and after U+00A0 is turned into a normal space).
NULL_TOKENS = ("", "na", "n/a", "null", "none", "nan", "-", "--", "#n/a")

# Spellings written to null_tokens.csv: every token, several casings, and
# padded forms. Every one of these must load as NULL.
NULL_TOKEN_VARIANTS = (
    "",
    "   ",
    "na",
    "NA",
    "Na",
    "n/a",
    "N/A",
    "null",
    "NULL",
    "Null",
    "none",
    "None",
    "NONE",
    "nan",
    "NaN",
    "NAN",
    "-",
    "--",
    "#n/a",
    "#N/A",
    "  null  ",
    " NA ",
    "\tNone\t",
)

EXPECTED: dict[str, dict[str, str]] = {
    # ISO and %m/%d/%Y in one column; some second parts > 12, so month-first.
    "dates_mixed_iso_us.csv": {"id": "integer", "order_date": "date"},
    # %d/%m/%Y; some first parts > 12, so day-first.
    "dates_dd_mm.csv": {"id": "integer", "order_date": "date"},
    # %m-%d-%Y with dashes (US vendors); some second parts > 12, so month-first.
    "dates_dash_us.csv": {"id": "integer", "order_date": "date"},
    # Every part <= 12. Auto mode must exit 2 (see EXPECTED_EXIT_CODES);
    # with --date-order mdy or dmy it is a date.
    "dates_ambiguous.csv": {"id": "integer", "order_date": "date"},
    # $, thousands commas, (45.00) negatives, currency symbol/code with
    # whitespace on either side.
    "prices_us.csv": {"id": "integer", "price": "decimal"},
    # 1.234,50 style; decimal separator detected per column.
    "prices_european.csv": {"id": "integer", "price": "decimal"},
    # Padded and mixed case; tagged email and lowercased.
    "emails_messy.csv": {"id": "integer", "email": "string"},
    # Every NULL_TOKEN_VARIANTS entry in both non-id columns.
    "null_tokens.csv": {"id": "integer", "quantity": "integer", "name": "string"},
    # Leading zeros: must stay string.
    "zip_codes.csv": {"id": "integer", "zip": "string"},
    # UTF-8 with BOM: first column must be "id", not "﻿id".
    "utf8_bom.csv": {"id": "integer", "name": "string"},
    # cp1252 (café, naïve, €, curly quotes): not valid UTF-8.
    "cp1252.csv": {"id": "integer", "name": "string"},
    # \r\n line endings.
    "crlf.csv": {"id": "integer", "name": "string", "quantity": "integer"},
    # Padded, punctuated and duplicate-after-cleaning headers.
    "ugly_headers.csv": {
        "order_date": "date",
        "price": "decimal",
        "price_2": "decimal",
        "customer_name": "string",
    },
    # yes/no/Y/N in mixed case.
    "booleans.csv": {"id": "integer", "active": "boolean"},
    # One short row, one long row (both rejects). Quoted fields with the
    # delimiter, a newline and escaped quotes must count as one field each.
    "ragged_rows.csv": {"id": "integer", "name": "string", "quantity": "integer"},
    # 18/20 valid dates (90%): under --min-match 0.98 but over 80%, so it
    # stays string with a near-miss warning (see EXPECTED_WARNINGS).
    "near_miss.csv": {"id": "integer", "event_date": "string"},
    # UTF-8 BOM + CRLF + ugly headers + mixed ISO/US dates + $ and (x)
    # prices + messy emails + null tokens + zips + yes/no flags, and three
    # rows that must go to rejects.
    "company_x_orders.csv": {
        "order_id": "integer",
        "order_date": "date",
        "customer_email": "string",
        "price": "decimal",
        "qty": "integer",
        "zip": "string",
        "shipped": "boolean",
    },
}

EXPECTED_HEADER_MAP: dict[str, dict[str, str]] = {
    "ugly_headers.csv": {
        " Order Date ": "order_date",
        "Price ($)": "price",
        "price": "price_2",
        "Customer  NAME": "customer_name",
    },
    "company_x_orders.csv": {
        "Order ID": "order_id",
        " Order Date ": "order_date",
        "Customer Email ": "customer_email",
        "Price ($)": "price",
        "Qty": "qty",
        "ZIP": "zip",
        "Shipped?": "shipped",
    },
}

# Columns that must get semantic_type="email" (and so be lowercased).
EXPECTED_SEMANTIC: dict[str, dict[str, str]] = {
    "emails_messy.csv": {"email": "email"},
    "company_x_orders.csv": {"customer_email": "email"},
}

# Rows that must go to rejects: first-field value (the row id) -> text the
# reject reason must contain. For a failed cast that is the column name; for
# a ragged row it is the exact reason from CLAUDE.md.
EXPECTED_REJECTS: dict[str, dict[str, str]] = {
    "company_x_orders.csv": {
        "1013": "order_date",  # 2024-13-45
        "1017": "price",  # "twelve dollars"
        "1021": "qty",  # "lots"
    },
    "ragged_rows.csv": {
        "4": "expected 3 fields, got 2",
        "5": "expected 3 fields, got 4",
    },
}

# Near-miss warnings: column -> (type it almost was, match rate, values that
# didn't match).
EXPECTED_WARNINGS: dict[str, dict[str, tuple[str, float, tuple[str, ...]]]] = {
    "near_miss.csv": {"event_date": ("date", 0.9, ("TBD", "2024-02-30"))},
}

# Good rows each file should load (rejects excluded).
EXPECTED_ROW_COUNTS: dict[str, int] = {
    "dates_mixed_iso_us.csv": 8,
    "dates_dd_mm.csv": 8,
    "dates_dash_us.csv": 8,
    "dates_ambiguous.csv": 6,
    "prices_us.csv": 11,
    "prices_european.csv": 7,
    "emails_messy.csv": 6,
    "null_tokens.csv": len(NULL_TOKEN_VARIANTS) + 2,
    "zip_codes.csv": 6,
    "utf8_bom.csv": 3,
    "cp1252.csv": 4,
    "crlf.csv": 4,
    "ugly_headers.csv": 4,
    "booleans.csv": 8,
    "ragged_rows.csv": 6,
    "near_miss.csv": 20,
    # 400 rows, 3 rejects: 0.75%, under the default --max-reject-rate 0.01.
    "company_x_orders.csv": 397,
}

# Exit codes with default flags; files not listed should exit 0.
EXPECTED_EXIT_CODES: dict[str, int] = {
    "dates_ambiguous.csv": 2,
    # 2 of 8 rows rejected: over --max-reject-rate 0.01 (files still written).
    "ragged_rows.csv": 1,
}

# Exit codes with --strict-types, where they differ from the defaults.
EXPECTED_STRICT_EXIT_CODES: dict[str, int] = {
    "near_miss.csv": 2,
}
