"""Generate messy CSV fixtures into tests/fixtures/data/.

Each file holds one problem, so a failing test points straight at it.
company_x_orders.csv is the exception: it combines most of them.

Run (PowerShell):  uv run python tests/fixtures/make_fixtures.py

The output is deterministic and committed; tests/test_fixtures.py checks that
the committed files still match this script and expected.py.
"""

from __future__ import annotations

import csv
import io
from datetime import date, timedelta
from pathlib import Path

try:  # imported as a package (pytest, python -m tests.fixtures.make_fixtures)
    from .expected import (
        EXPECTED,
        EXPECTED_HEADER_MAP,
        EXPECTED_REJECTS,
        EXPECTED_ROW_COUNTS,
        NULL_TOKEN_VARIANTS,
    )
except ImportError:  # run as a script
    from expected import (  # type: ignore[no-redef]
        EXPECTED,
        EXPECTED_HEADER_MAP,
        EXPECTED_REJECTS,
        EXPECTED_ROW_COUNTS,
        NULL_TOKEN_VARIANTS,
    )

DATA_DIR = Path(__file__).parent / "data"

# Encoding of each file that is not plain UTF-8.
ENCODINGS = {
    "utf8_bom.csv": "utf-8-sig",
    "cp1252.csv": "cp1252",
    "company_x_orders.csv": "utf-8-sig",
}

Row = list[str]


def _write(
    out_dir: Path,
    name: str,
    header: Row,
    rows: list[Row],
    *,
    newline: str = "\n",
) -> None:
    """Write header + rows as exact bytes, in the encoding from ENCODINGS."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator=newline, quoting=csv.QUOTE_MINIMAL)
    writer.writerow(header)
    writer.writerows(rows)
    data = buf.getvalue().encode(ENCODINGS.get(name, "utf-8"))
    (out_dir / name).write_bytes(data)


def _numbered(values: list[str]) -> list[Row]:
    return [[str(i), v] for i, v in enumerate(values, start=1)]


# --- one problem per file -------------------------------------------------


def dates_mixed_iso_us(out_dir: Path) -> None:
    values = [
        "2024-01-15",
        "03/22/2024",  # second part > 12: month-first
        "2024-02-29",
        "12/31/2023",
        "2024-07-04",
        "04/13/2024",
        "1/5/2024",  # no zero padding
        "2023-11-30",
    ]
    _write(out_dir, "dates_mixed_iso_us.csv", ["id", "order_date"], _numbered(values))


def dates_dd_mm(out_dir: Path) -> None:
    values = [
        "15/01/2024",  # first part > 12: day-first
        "03/02/2024",
        "29/02/2024",
        "31/12/2023",
        "01/07/2024",
        "13/04/2024",
        "05/11/2024",
        "20/06/2024",
    ]
    _write(out_dir, "dates_dd_mm.csv", ["id", "order_date"], _numbered(values))


def dates_dash_us(out_dir: Path) -> None:
    values = [
        "12-11-2026",
        "01-13-2026",  # second part > 12: month-first
        "3-5-2026",  # unpadded
        "11-30-2026",
        "07-04-2026",
        "02-28-2026",
        "10-01-2026",
        "06-15-2026",
    ]
    _write(out_dir, "dates_dash_us.csv", ["id", "order_date"], _numbered(values))


def dates_ambiguous(out_dir: Path) -> None:
    values = [
        "01/02/2024",
        "03/04/2024",
        "05/06/2024",
        "12/11/2023",
        "07/08/2024",
        "10/09/2024",
    ]
    _write(out_dir, "dates_ambiguous.csv", ["id", "order_date"], _numbered(values))


def prices_us(out_dir: Path) -> None:
    values = [
        "$12.00",
        "1,234.50",
        "(45.00)",  # accounting negative
        "$1,000,000.99",
        "0.99",
        "$(7.25)",
        "-3.50",
        " $ 19.99 ",  # padded, space after $
        "19.99 $",  # symbol after the number
        "USD 19.99",  # currency code
        "100",
    ]
    _write(out_dir, "prices_us.csv", ["id", "price"], _numbered(values))


def prices_european(out_dir: Path) -> None:
    values = ["1.234,50", "12,00", "0,99", "1.000.000,00", "-45,00", "7,5", "999,99"]
    _write(out_dir, "prices_european.csv", ["id", "price"], _numbered(values))


def emails_messy(out_dir: Path) -> None:
    values = [
        "alice@example.com",
        "  Bob@Example.COM",
        "CAROL@EXAMPLE.COM  ",
        "\tdave@example.org\t",
        " Eve.Smith@Mail.Example.net ",  # non-breaking space
        "frank+orders@example.com",
    ]
    _write(out_dir, "emails_messy.csv", ["id", "email"], _numbered(values))


def null_tokens(out_dir: Path) -> None:
    rows = [["1", "5", "widget"], ["2", "10", "gadget"]]
    rows += [[str(i), tok, tok] for i, tok in enumerate(NULL_TOKEN_VARIANTS, start=3)]
    _write(out_dir, "null_tokens.csv", ["id", "quantity", "name"], rows)


def zip_codes(out_dir: Path) -> None:
    values = ["02134", "00501", "90210", "07030", "10001", "01002"]
    _write(out_dir, "zip_codes.csv", ["id", "zip"], _numbered(values))


def utf8_bom(out_dir: Path) -> None:
    _write(
        out_dir, "utf8_bom.csv", ["id", "name"], _numbered(["Zoë", "plain", "Ångström"])
    )


def cp1252(out_dir: Path) -> None:
    values = ["café", "naïve", "price in €", "“smart quotes”"]
    _write(out_dir, "cp1252.csv", ["id", "name"], _numbered(values))


def crlf(out_dir: Path) -> None:
    rows = [
        ["1", "alpha", "3"],
        ["2", "beta", "7"],
        ["3", "gamma", "0"],
        ["4", "delta", "12"],
    ]
    _write(out_dir, "crlf.csv", ["id", "name", "quantity"], rows, newline="\r\n")


def ugly_headers(out_dir: Path) -> None:
    rows = [
        ["2024-01-15", "$12.00", "12.00", "Alice"],
        ["2024-02-01", "$8.50", "8.50", "Bob"],
        ["2024-03-10", "$100.00", "100.00", "Carol"],
        ["2024-04-22", "$0.99", "0.99", "Dave"],
    ]
    header = list(EXPECTED_HEADER_MAP["ugly_headers.csv"])
    _write(out_dir, "ugly_headers.csv", header, rows)


def booleans(out_dir: Path) -> None:
    values = ["yes", "no", "Y", "N", "Yes", "NO", "y", "n"]
    _write(out_dir, "booleans.csv", ["id", "active"], _numbered(values))


def ragged_rows(out_dir: Path) -> None:
    rows = [
        ["1", "alpha", "3"],
        ["2", "beta, the second", "7"],  # quoted: contains the delimiter
        ["3", "gamma\nspans two lines", "5"],  # quoted: contains a newline
        ["4", "delta"],  # short: reject
        ["5", "epsilon", "2", "extra"],  # long: reject
        ["6", 'zeta "z" six', "9"],  # quoted: contains escaped quotes
        ["7", "eta", "1"],
        ["8", "theta", "4"],
    ]
    _write(out_dir, "ragged_rows.csv", ["id", "name", "quantity"], rows)


def near_miss(out_dir: Path) -> None:
    start = date(2024, 3, 1)
    values = [(start + timedelta(days=7 * i)).isoformat() for i in range(20)]
    values[6] = "TBD"
    values[13] = "2024-02-30"  # looks like a date, isn't one
    _write(out_dir, "near_miss.csv", ["id", "event_date"], _numbered(values))


# --- the combined file ----------------------------------------------------

COMPANY_X_ROWS = 400
_NAMES = [
    "alice",
    "bob",
    "carol",
    "dave",
    "eve",
    "frank",
    "grace",
    "heidi",
    "ivan",
    "judy",
]
_EMAIL_STYLES = [
    "{}@example.com",
    "  {}@Example.COM",
    "{}@EXAMPLE.COM  ",
    " {}@example.net ",
    "{}@example.org",
]
_ZIPS = ["02134", "00501", "90210", "07030", "10001", "01002"]
_BOOLS = ["yes", "Y", "no", "N", "Yes", "NO", "y", "n"]
_NULLS = ["", "N/A", "null", "NA", "-", "--", "None", "#N/A", "nan"]


def _null(i: int) -> str:
    return _NULLS[i % len(_NULLS)]


def _company_x_row(i: int) -> Row:
    order_id = str(1001 + i)

    day = date(2024, 1, 1) + timedelta(days=i)
    order_date = day.strftime("%m/%d/%Y") if i % 3 == 1 else day.isoformat()
    if i % 97 == 7:
        order_date = _null(i)

    name = _NAMES[i % len(_NAMES)]
    email = _EMAIL_STYLES[i % len(_EMAIL_STYLES)].format(f"{name}{i}")
    if i % 89 == 5:
        email = _null(i)

    amount = (i * 137) % 250_000 / 100
    if i % 11 == 3:
        price = f"({amount:.2f})"
    elif i % 4 == 0:
        price = f"${amount:,.2f}"
    elif i % 4 == 1:
        price = f"{amount:,.2f}"
    else:
        price = f"${amount:.2f}"
    if i % 83 == 9:
        price = _null(i)

    qty = str(1 + i % 12) if i % 79 != 4 else _null(i)
    zip_code = _ZIPS[i % len(_ZIPS)] if i % 71 != 2 else _null(i)
    shipped = _BOOLS[i % len(_BOOLS)] if i % 73 != 6 else _null(i)
    return [order_id, order_date, email, price, qty, zip_code, shipped]


def company_x_orders(out_dir: Path) -> None:
    rows = [_company_x_row(i) for i in range(COMPANY_X_ROWS)]
    # One bad value per reject row (index = order_id - 1001).
    rows[12][1] = "2024-13-45"
    rows[16][3] = "twelve dollars"
    rows[20][4] = "lots"
    header = list(EXPECTED_HEADER_MAP["company_x_orders.csv"])
    _write(out_dir, "company_x_orders.csv", header, rows, newline="\r\n")


GENERATORS = [
    dates_mixed_iso_us,
    dates_dd_mm,
    dates_dash_us,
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
    ragged_rows,
    near_miss,
    company_x_orders,
]


def generate(out_dir: Path) -> None:
    """Write every fixture into out_dir, then check it against expected.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.csv"):
        old.unlink()
    for gen in GENERATORS:
        gen(out_dir)
    check(out_dir)


def check(out_dir: Path) -> None:
    """Fail if the files in out_dir disagree with expected.py."""
    written = {p.name for p in out_dir.glob("*.csv")}
    assert written == set(EXPECTED), (
        f"files vs EXPECTED differ: {sorted(written ^ set(EXPECTED))}"
    )
    for name, types in EXPECTED.items():
        text = (out_dir / name).read_bytes().decode(ENCODINGS.get(name, "utf-8"))
        header, *rows = csv.reader(io.StringIO(text, newline=""))
        raw_to_clean = EXPECTED_HEADER_MAP.get(name, {h: h for h in header})
        assert header == list(raw_to_clean), f"{name}: raw header {header}"
        assert list(raw_to_clean.values()) == list(types), (
            f"{name}: clean names != EXPECTED"
        )
        good = len(rows) - len(EXPECTED_REJECTS.get(name, {}))
        assert good == EXPECTED_ROW_COUNTS[name], f"{name}: {good} good rows"


def main() -> None:
    generate(DATA_DIR)
    print(f"wrote {len(GENERATORS)} fixtures to {DATA_DIR}")


if __name__ == "__main__":
    main()
