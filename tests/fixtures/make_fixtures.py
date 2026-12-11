"""Generate messy CSV fixtures into tests/fixtures/data/.

Each file holds one problem, so a failing test points straight at it.
company_x_orders.csv is the exception: it combines most of them.

Run:  uv run python tests/fixtures/make_fixtures.py

The output is deterministic, so the committed files can be regenerated and
diffed. Expected types live in expected.py; this script checks every file it
writes against them.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

try:  # imported as a package (python -m tests.fixtures.make_fixtures, pytest)
    from .expected import EXPECTED, EXPECTED_REJECTS, EXPECTED_ROW_COUNTS, NULL_TOKENS
except ImportError:  # run as a script
    from expected import EXPECTED, EXPECTED_REJECTS, EXPECTED_ROW_COUNTS, NULL_TOKENS

DATA_DIR = Path(__file__).parent / "data"

Row = list[str]


def _render(header: Row, rows: list[Row], newline: str = "\n") -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator=newline, quoting=csv.QUOTE_MINIMAL)
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def _write(
    name: str,
    header: Row,
    rows: list[Row],
    *,
    encoding: str = "utf-8",
    newline: str = "\n",
    raw_tail: str = "",
) -> None:
    """Write header+rows with exact bytes. raw_tail is appended unescaped
    (for malformed lines the csv module refuses to produce)."""
    text = _render(header, rows, newline) + raw_tail
    (DATA_DIR / name).write_bytes(text.encode(encoding))


# --- one problem per file -------------------------------------------------


def dates_mixed_iso_us() -> None:
    _write(
        "dates_mixed_iso_us.csv",
        ["id", "order_date"],
        [
            ["1", "2024-01-15"],
            ["2", "03/22/2024"],
            ["3", "2024-02-29"],
            ["4", "12/31/2023"],
            ["5", "2024-07-04"],
            ["6", "04/13/2024"],
            ["7", "1/5/2024"],  # no zero padding
            ["8", "2023-11-30"],
        ],
    )


def dates_dd_mm() -> None:
    _write(
        "dates_dd_mm.csv",
        ["id", "order_date"],
        [
            ["1", "15/01/2024"],  # day > 12
            ["2", "03/02/2024"],
            ["3", "29/02/2024"],  # day > 12, leap day
            ["4", "31/12/2023"],
            ["5", "01/07/2024"],
            ["6", "13/04/2024"],
            ["7", "05/11/2024"],
            ["8", "20/06/2024"],
        ],
    )


def dates_ambiguous() -> None:
    _write(
        "dates_ambiguous.csv",
        ["id", "order_date"],
        [
            ["1", "01/02/2024"],
            ["2", "03/04/2024"],
            ["3", "05/06/2024"],
            ["4", "12/11/2023"],
            ["5", "07/08/2024"],
            ["6", "10/09/2024"],
        ],
    )


def prices_us() -> None:
    _write(
        "prices_us.csv",
        ["id", "price"],
        [
            ["1", "$12.00"],
            ["2", "1,234.50"],
            ["3", "(45.00)"],  # accounting negative
            ["4", "$1,000,000.99"],
            ["5", "0.99"],
            ["6", "$(7.25)"],
            ["7", "-3.50"],
            ["8", " $ 19.99 "],  # padded, space after $
            ["9", "100"],
        ],
    )


def prices_european() -> None:
    _write(
        "prices_european.csv",
        ["id", "price"],
        [
            ["1", "1.234,50"],
            ["2", "12,00"],
            ["3", "0,99"],
            ["4", "1.000.000,00"],
            ["5", "-45,00"],
            ["6", "7,5"],
            ["7", "999,99"],
        ],
    )


def emails_messy() -> None:
    _write(
        "emails_messy.csv",
        ["id", "email"],
        [
            ["1", "alice@example.com"],
            ["2", "  Bob@Example.COM"],
            ["3", "CAROL@EXAMPLE.COM  "],
            ["4", "\tdave@example.org\t"],
            ["5", " Eve.Smith@Mail.Example.net "],
            ["6", "frank+orders@example.com"],
        ],
    )


def null_tokens() -> None:
    rows = [["1", "5", "widget"], ["2", "10", "gadget"]]
    for i, token in enumerate(NULL_TOKENS, start=3):
        rows.append([str(i), token, token])
    _write("null_tokens.csv", ["id", "quantity", "name"], rows)


def zip_codes() -> None:
    _write(
        "zip_codes.csv",
        ["id", "zip"],
        [
            ["1", "02134"],
            ["2", "00501"],
            ["3", "90210"],
            ["4", "07030"],
            ["5", "10001"],
            ["6", "01002"],
        ],
    )


def utf8_bom() -> None:
    _write(
        "utf8_bom.csv",
        ["id", "name"],
        [["1", "Zoë"], ["2", "plain"], ["3", "Ångström"]],
        encoding="utf-8-sig",
    )


def cp1252() -> None:
    _write(
        "cp1252.csv",
        ["id", "name"],
        [["1", "café"], ["2", "naïve"], ["3", "price in €"], ["4", "“smart quotes”"]],
        encoding="cp1252",
    )


def crlf() -> None:
    _write(
        "crlf.csv",
        ["id", "name", "quantity"],
        [["1", "alpha", "3"], ["2", "beta", "7"], ["3", "gamma", "0"], ["4", "delta", "12"]],
        newline="\r\n",
    )


def ugly_headers() -> None:
    _write(
        "ugly_headers.csv",
        [" Order Date ", "Price ($)", "price", "Customer  NAME"],
        [
            ["2024-01-15", "$12.00", "12.00", "Alice"],
            ["2024-02-01", "$8.50", "8.50", "Bob"],
            ["2024-03-10", "$100.00", "100.00", "Carol"],
            ["2024-04-22", "$0.99", "0.99", "Dave"],
        ],
    )


def booleans() -> None:
    _write(
        "booleans.csv",
        ["id", "active"],
        [
            ["1", "yes"],
            ["2", "no"],
            ["3", "Y"],
            ["4", "N"],
            ["5", "Yes"],
            ["6", "NO"],
            ["7", "y"],
            ["8", "n"],
        ],
    )


# --- the combined file ----------------------------------------------------


def company_x_orders() -> None:
    header = ["Order ID", " Order Date ", "Customer Email ", "Price ($)", "Qty", "ZIP", "Shipped?"]
    rows = [
        ["1001", "2024-01-15", "alice@example.com", "$12.00", "2", "02134", "yes"],
        ["1002", "03/22/2024", "  Bob@Example.COM", "$1,234.50", "1", "00501", "Y"],
        ["1003", "2024-02-29", "CAROL@EXAMPLE.COM  ", "(45.00)", "1", "90210", "no"],
        ["1004", "12/31/2023", "dave@example.org", "$0.99", "N/A", "07030", "N"],
        ["1005", "2024-03-01", "N/A", "$8.50", "3", "10001", "Yes"],
        ["1006", "04/13/2024", " Eve@Example.net ", "$19.99", "4", "null", "NO"],
        ["1007", "2024-04-02", "frank@example.com", "NULL", "1", "01002", "y"],
        ["1008", "", "grace@example.com", "$5.00", "2", "02134", "n"],
        ["1009", "2024-05-05", "heidi@example.com", "$(7.25)", "1", "00501", "-"],
        ["1010", "06/15/2024", "  IVAN@example.com", "$250.00", "10", "90210", "yes"],
        ["1011", "2024-06-30", "judy@example.com", "$1,000.00", "NA", "07030", "no"],
        ["1012", "07/04/2024", "#N/A", "$3.10", "1", "10001", "Y"],
        ["1013", "2024-13-45", "mallory@example.com", "$9.99", "1", "02134", "yes"],  # reject
        ["1014", "2024-07-20", "niaj@Example.com", "$15.00", "2", "None", "N"],
        ["1015", "08/19/2024", "olivia@example.com", "(12.50)", "1", "01002", "yes"],
        ["1016", "2024-08-31", "peggy@example.com ", "$60.00", "6", "00501", "no"],
        ["1017", "2024-09-01", "rupert@example.com", "twelve dollars", "1", "90210", "y"],  # reject
        ["1018", "09/14/2024", "SYBIL@EXAMPLE.COM", "$42.00", "--", "07030", "n"],
        ["1019", "2024-10-10", "trent@example.com", "$0.50", "50", "10001", "?"],
        ["1020", "10/31/2024", "  victor@example.com  ", "$75.25", "3", "02134", "Yes"],
        ["1022", "2024-11-11", "walter@example.com", "$11.11", "1", "01002", "nan"],
        ["1023", "11/28/2024", "none", "$2,500.00", "1", "00501", "NO"],
        ["1024", "2024-12-24", "yolanda@example.com", "$99.99", "2", "90210", "y"],
    ]
    # 1021 has too few fields; the csv module won't write that, so append raw.
    _write(
        "company_x_orders.csv",
        header,
        rows,
        encoding="utf-8-sig",
        newline="\r\n",
        raw_tail="1021,2024-11-01,zed@example.com\r\n",
    )


GENERATORS = [
    dates_mixed_iso_us,
    dates_dd_mm,
    dates_ambiguous,
    prices_us,
    prices_european,
    emails_messy,
    null_tokens,
    zip_codes,
    utf8_bom,
    cp1252,
    crlf,
    ugly_headers,
    booleans,
    company_x_orders,
]

ENCODINGS = {"utf8_bom.csv": "utf-8-sig", "cp1252.csv": "cp1252", "company_x_orders.csv": "utf-8-sig"}


def _check() -> None:
    """Make sure every written file agrees with expected.py."""
    written = {p.name for p in DATA_DIR.glob("*.csv")}
    assert written == set(EXPECTED), f"files vs EXPECTED differ: {written ^ set(EXPECTED)}"
    for name, types in EXPECTED.items():
        text = (DATA_DIR / name).read_bytes().decode(ENCODINGS.get(name, "utf-8"))
        header, *rows = list(csv.reader(io.StringIO(text, newline="")))
        assert header == list(types), f"{name}: header {header} != {list(types)}"
        good = len(rows) - len(EXPECTED_REJECTS.get(name, []))
        assert good == EXPECTED_ROW_COUNTS[name], f"{name}: {good} good rows"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for old in DATA_DIR.glob("*.csv"):
        old.unlink()
    for gen in GENERATORS:
        gen()
    _check()
    print(f"wrote {len(GENERATORS)} fixtures to {DATA_DIR}")


if __name__ == "__main__":
    main()
