"""Generate a big, messy Company X style orders CSV for benchmarking neatload.

    uv run python scripts/make_big_file.py                     # ~800 MB, big_orders.csv
    uv run python scripts/make_big_file.py --size-mb 5 --out x.csv

Same kinds of mess as tests/fixtures (company_x_orders.csv): ISO and US
dates mixed in one column, prices with $, thousands separators and (x)
negatives, padded mixed-case emails, null tokens, zip codes with leading
zeros, yes/Y/no booleans. On top of that, a notes column with quoted commas,
escaped quotes and quoted multi-line fields, and about 0.1% bad rows
(cast failures and ragged rows), counted exactly so a run can be checked.

Deterministic: the same --size-mb always gives the same bytes.
The output is ignored by git (see .gitignore).
"""

import argparse
import csv
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

HEADER = [
    "Order ID",
    " Order Date ",
    "Customer Email ",
    "Price ($)",
    "Qty",
    "ZIP",
    "Shipped?",
    "Notes",
]
NAMES = [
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
EMAIL_STYLES = [
    "{}@example.com",
    "  {}@Example.COM",
    "{}@EXAMPLE.COM  ",
    " {}@example.net ",
    "{}@example.org",
]
ZIPS = ["02134", "00501", "90210", "07030", "10001", "01002"]
BOOLS = ["yes", "Y", "no", "N", "Yes", "NO", "y", "n"]
NULLS = ["", "N/A", "null", "NA", "-", "--", "None", "#N/A", "nan"]
NOTES = [
    "",
    "",
    "",
    "gift wrap",
    "Leave at back door, ring twice",  # quoted comma
    'Customer says "urgent"',  # escaped quotes
    "Deliver after 5pm\nCall first",  # quoted multi-line field
    "",
]
BASE_DAY = date(2020, 1, 1)
BAD_EVERY = 1000  # one bad row per 1,000: 0.1%
BAD_KINDS = ["bad date", "bad price", "bad qty", "ragged long", "ragged short"]


def row(i: int) -> tuple[list[str], str | None]:
    """Row i and its kind of badness (None for a good row)."""
    day = BASE_DAY + timedelta(days=i % 3000)
    order_date = day.strftime("%m/%d/%Y") if i % 3 == 1 else day.isoformat()
    if i % 97 == 7:
        order_date = NULLS[i % len(NULLS)]

    email = EMAIL_STYLES[i % len(EMAIL_STYLES)].format(f"{NAMES[i % len(NAMES)]}{i}")
    if i % 89 == 5:
        email = NULLS[i % len(NULLS)]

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
        price = NULLS[i % len(NULLS)]

    fields = [
        str(1001 + i),
        order_date,
        email,
        price,
        str(1 + i % 12) if i % 79 != 4 else NULLS[i % len(NULLS)],
        ZIPS[i % len(ZIPS)] if i % 71 != 2 else NULLS[i % len(NULLS)],
        BOOLS[i % len(BOOLS)] if i % 73 != 6 else NULLS[i % len(NULLS)],
        NOTES[i % len(NOTES)],
    ]
    if i % BAD_EVERY != BAD_EVERY // 2:
        return fields, None
    kind = BAD_KINDS[(i // BAD_EVERY) % len(BAD_KINDS)]
    if kind == "bad date":
        fields[1] = "2024-13-45"
    elif kind == "bad price":
        fields[3] = "twelve dollars"
    elif kind == "bad qty":
        fields[4] = "lots"
    elif kind == "ragged long":
        fields.append("extra")
    else:
        fields.pop()
    return fields, kind


def generate(out: Path, size_mb: float) -> tuple[int, Counter[str]]:
    target = int(size_mb * 1_000_000)
    bad: Counter[str] = Counter()
    i = 0
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\r\n")
        writer.writerow(HEADER)
        while True:
            batch = []
            for _ in range(10_000):
                fields, kind = row(i)
                batch.append(fields)
                if kind:
                    bad[kind] += 1
                i += 1
            writer.writerows(batch)
            if f.tell() >= target:
                return i, bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--size-mb", type=float, default=800.0)
    parser.add_argument("--out", type=Path, default=Path("big_orders.csv"))
    args = parser.parse_args()
    started = time.perf_counter()
    records, bad = generate(args.out, args.size_mb)
    size = args.out.stat().st_size
    print(
        f"wrote {args.out} ({size / 1e6:,.1f} MB) in {time.perf_counter() - started:.1f} s"
    )
    print(
        f"records: {records:,}  bad: {sum(bad.values()):,} ({dict(sorted(bad.items()))})"
    )


if __name__ == "__main__":
    main()
