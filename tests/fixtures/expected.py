"""Expected column types for each generated fixture in tests/fixtures/data/.

Keys of EXPECTED are file names; values map the column header *exactly as it
appears in the raw file* (padding and case included) to the type neatload
should infer for it.

Type vocabulary:
    "string"  - free text; also anything that must not be coerced
                (zip codes with leading zeros, fully ambiguous dates)
    "int"     - whole numbers
    "decimal" - money / fixed-point numbers
    "bool"    - yes/no style flags
    "date"    - calendar dates
"""

TYPES = frozenset({"string", "int", "decimal", "bool", "date"})

# Every token that must be read as null. Matching is exact after stripping
# surrounding whitespace.
NULL_TOKENS = (
    "",
    "NA",
    "N/A",
    "n/a",
    "na",
    "NULL",
    "null",
    "Null",
    "None",
    "none",
    "NaN",
    "nan",
    "#N/A",
    "-",
    "--",
    "?",
)

EXPECTED: dict[str, dict[str, str]] = {
    # ISO and MM/DD/YYYY in one column; MM/DD rows include days > 12.
    "dates_mixed_iso_us.csv": {"id": "int", "order_date": "date"},
    # DD/MM/YYYY; some days > 12 so the order can be proven.
    "dates_dd_mm.csv": {"id": "int", "order_date": "date"},
    # Every part <= 12: day/month order can't be determined, so this stays text.
    "dates_ambiguous.csv": {"id": "int", "order_date": "string"},
    # $, thousands commas, and accounting negatives such as (45.00).
    "prices_us.csv": {"id": "int", "price": "decimal"},
    # 1.234,50 style: dot for thousands, comma for decimals.
    "prices_european.csv": {"id": "int", "price": "decimal"},
    # Padding and mixed case; values should be trimmed and lowercased.
    "emails_messy.csv": {"id": "int", "email": "string"},
    # Each NULL_TOKENS entry appears in every non-id column.
    "null_tokens.csv": {"id": "int", "quantity": "int", "name": "string"},
    # Leading zeros must survive.
    "zip_codes.csv": {"id": "int", "zip": "string"},
    # UTF-8 with a byte-order mark: the first header must be "id", not "﻿id".
    "utf8_bom.csv": {"id": "int", "name": "string"},
    # cp1252 bytes (café, naïve, €), not valid UTF-8.
    "cp1252.csv": {"id": "int", "name": "string"},
    # \r\n line endings.
    "crlf.csv": {"id": "int", "name": "string", "quantity": "int"},
    # Padded, punctuated and near-duplicate headers.
    "ugly_headers.csv": {
        " Order Date ": "date",
        "Price ($)": "decimal",
        "price": "decimal",
        "Customer  NAME": "string",
    },
    # yes/no/Y/N in mixed case.
    "booleans.csv": {"id": "int", "active": "bool"},
    # Most of the above together (UTF-8 BOM, CRLF, ugly headers, mixed dates,
    # $ and (x) prices, messy emails, null tokens, zips, booleans), plus rows
    # that belong in rejects.
    "company_x_orders.csv": {
        "Order ID": "int",
        " Order Date ": "date",
        "Customer Email ": "string",
        "Price ($)": "decimal",
        "Qty": "int",
        "ZIP": "string",
        "Shipped?": "bool",
    },
}

# Rows that can't be loaded, given by their "Order ID" value. Each has exactly
# one problem.
EXPECTED_REJECTS: dict[str, list[str]] = {
    "company_x_orders.csv": [
        "1013",  # impossible date 2024-13-45
        "1017",  # price "twelve dollars"
        "1021",  # too few fields
    ],
}

# Good rows each file should load (rejects excluded).
EXPECTED_ROW_COUNTS: dict[str, int] = {
    "dates_mixed_iso_us.csv": 8,
    "dates_dd_mm.csv": 8,
    "dates_ambiguous.csv": 6,
    "prices_us.csv": 9,
    "prices_european.csv": 7,
    "emails_messy.csv": 6,
    "null_tokens.csv": len(NULL_TOKENS) + 2,
    "zip_codes.csv": 6,
    "utf8_bom.csv": 3,
    "cp1252.csv": 4,
    "crlf.csv": 4,
    "ugly_headers.csv": 4,
    "booleans.csv": 8,
    "company_x_orders.csv": 21,
}
