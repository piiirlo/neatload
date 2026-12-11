"""The big-file generator, at a size small enough for CI.

The real ~800 MB benchmark is run by hand (see scripts/make_big_file.py);
it never runs in CI.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import polars as pl

from neatload import NeatloadConfig, to_parquet

SCRIPT = Path(__file__).parents[1] / "scripts" / "make_big_file.py"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_big_file", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_file_loads_with_exact_reject_counts(tmp_path: Path) -> None:
    gen = _load_generator()
    src = tmp_path / "big_orders.csv"
    records, bad = gen.generate(src, size_mb=1)
    assert sum(bad.values()) == records // gen.BAD_EVERY  # 0.1%

    report = to_parquet(NeatloadConfig(input_path=src)).report
    assert report.rows_read == records
    assert report.rows_rejected == sum(bad.values())
    assert report.ragged_rows == bad["ragged long"] + bad["ragged short"]
    assert report.cast_failures == bad["bad date"] + bad["bad price"] + bad["bad qty"]
    assert report.malformed_rows == 0

    df = pl.read_parquet(tmp_path / "big_orders.parquet")
    assert df.height == records - sum(bad.values())
    assert df.schema["order_date"] == pl.Date
    assert df.schema["price"] == pl.Decimal(10, 2)  # up to 2,499.99: 4 + 2 + 4 headroom
    assert df.schema["zip"] == pl.String
    # Multi-line notes survive as one value.
    assert df.filter(pl.col("notes").str.contains("\n", literal=True)).height > 0
