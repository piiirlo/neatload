"""Output files: atomic temp-then-rename, overwrite rules, and the sinks.

Every output (Parquet, rejects CSV, .sql, report JSON) is first written to a
hidden temp name in the same folder, then renamed into place once the whole
run has succeeded. A crash never leaves a partial file under a final name,
and the rename stays on one volume, so it's a plain os.replace.

validate.run_validation runs the actual sinks in one pass; this module only
hands it the sink functions and temp paths.
"""

from __future__ import annotations

import contextlib
import os
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from types import TracebackType
from typing import Self

import polars as pl

from neatload.errors import ConfigError

PARQUET_COMPRESSION = "zstd"
# Rows per row group. ~123k rows is the size DuckDB and Arrow writers settle
# on: big enough for good compression and min/max statistics per group, small
# enough that readers can skip groups and stream them.
PARQUET_ROW_GROUP_SIZE = 122_880
TEMP_SUFFIX = ".neatload-tmp"


def check_outputs(paths: Iterable[Path], *, overwrite: bool) -> None:
    """Refuse (exit 2) if any output already exists and overwrite is off."""
    existing = [p for p in paths if p.exists()]
    if existing and not overwrite:
        names = ", ".join(str(p) for p in existing)
        raise ConfigError(
            f"Output already exists: {names}. Nothing was changed. Pass --overwrite to "
            "replace it, or choose another --output."
        )


def parquet_sink(path: Path) -> Callable[[pl.LazyFrame], pl.LazyFrame]:
    """A lazy Parquet sink: zstd, column statistics, fixed row group size."""

    def sink(lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.sink_parquet(
            path,
            compression=PARQUET_COMPRESSION,
            statistics=True,
            row_group_size=PARQUET_ROW_GROUP_SIZE,
            lazy=True,
        )

    return sink


class AtomicOutputs:
    """Hands out temp paths next to the final ones; commit() renames them in.

    Use as a context manager: on exit, any temp file not committed is deleted.
    """

    def __init__(self) -> None:
        self._pending: dict[Path, Path] = {}

    def temp_for(self, final: Path) -> Path:
        final.parent.mkdir(parents=True, exist_ok=True)
        temp = final.with_name(f".{final.name}.{uuid.uuid4().hex[:8]}{TEMP_SUFFIX}")
        self._pending[final] = temp
        return temp

    def write_text(self, final: Path, text: str) -> None:
        self.temp_for(final).write_text(text, encoding="utf-8", newline="")

    def discard(self, final: Path) -> None:
        """Drop one output: its temp file is deleted and it won't be committed."""
        temp = self._pending.pop(final, None)
        if temp is not None:
            temp.unlink(missing_ok=True)

    def commit(self) -> None:
        for final, temp in list(self._pending.items()):
            os.replace(temp, final)
            del self._pending[final]

    def close(self) -> None:
        for temp in self._pending.values():
            with contextlib.suppress(OSError):
                temp.unlink(missing_ok=True)
        self._pending.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
