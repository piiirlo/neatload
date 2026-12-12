"""Streaming pre-pass: encoding, record counting, ragged rows, sampling.

One pass over the file, line by line, never holding it in memory:

* the encoding is UTF-8 (BOM or not); if a byte isn't valid UTF-8 the pass
  restarts as cp1252, so cp1252 files are read twice in the worst case
* Python's csv module is the one parser that decides what a record is, so
  quoted delimiters, quoted newlines and escaped quotes count correctly, and
  bad quoting is reported instead of guessed (strict mode)
* records whose field count differs from the header are ragged: they go to
  a rejects-part file with their record number, line number and raw text
* a fixed-seed reservoir sample is drawn from the whole file

Polars then reads the good records lazily from a normalized copy written
during the same pass, as Parquet (every column a string, plus int64 record
and line numbers), in batches of COPY_BATCH_ROWS rows. Why a copy rather than pointing Polars at the
original: Polars and the csv module disagree on some inputs (old-Mac '\\r'
line endings, a quote right after a closing quote, short rows that Polars
pads with nulls, blank lines that Polars turns into all-null rows). If they
disagree, record numbers drift and rows get dropped or shifted with no
trace. With a copy, the csv module is the only parser, Polars only ever sees
already-split values, ragged rows are left out by construction, transcoding
comes free, and each row carries its own record and line number. The cost
is a temp file (compressed, so smaller than the input), written in a
streaming way: memory stays flat no matter how big the file is. Parquet
rather than CSV because Polars reads it in bounded row groups (its CSV
reader's memory grew with the file) and writing it is cheaper than
re-serializing every row as CSV.
"""

from __future__ import annotations

import atexit
import codecs
import csv
import math
import random
import shutil
import tempfile
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TextIO

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from neatload.errors import UnreadableInputError
from neatload.rules import normalize_headers

# Extra columns in the normalized copy. Clean column names never start with
# "_" (normalize_header strips it), so these can't clash with real columns.
RECORD_COL = "__record"  # 1-based record number, header excluded
LINE_COL = "__line"  # 1-based physical line where the record starts

DEFAULT_SAMPLE_ROWS = 10_000
DEFAULT_SEED = 1729
DEFAULT_MAX_RAGGED_KEPT = 1_000
COPY_BATCH_ROWS = 100_000  # rows per write (and row group) of the Parquet copy
COPY_COMPRESSION = "lz4"  # fast; the copy is read once or twice and deleted
_ROW_ID_TYPES = [pl.col(RECORD_COL).cast(pl.UInt64), pl.col(LINE_COL).cast(pl.UInt64)]
RAGGED_HEADER = ["record", "line", "expected_fields", "actual_fields", "reason", "raw"]


@dataclass(frozen=True)
class RaggedRecord:
    """A record that can't be loaded as a row: wrong field count, or bad quoting."""

    record: int  # 1-based, header excluded
    line: int  # 1-based physical line where it starts (differs once fields span lines)
    expected: int
    actual: (
        int | None
    )  # None when the quoting was malformed and fields can't be counted
    raw: str
    reason: str


@dataclass
class PrepassResult:
    """What the pre-pass found. Use as a context manager to delete temp files."""

    source: Path
    encoding: str  # "utf-8", "utf-8-sig" or "cp1252"
    read_path: Path  # normalized Parquet copy holding only the good records
    header: list[str]  # raw header, as in the file
    columns: list[str]  # clean names, as used in read_path
    total_records: int  # every record, header and blank lines excluded
    good_records: int
    ragged_count: int  # field-count mismatches and malformed quoting together
    malformed_count: int  # the malformed-quoting part of ragged_count
    ragged: list[RaggedRecord]  # the first max_ragged_kept, for the report
    ragged_path: Path  # every ragged record, as CSV (RAGGED_HEADER)
    blank_lines: int
    sample: list[list[str]]  # raw values, in file order
    work_dir: Path = field(repr=False)

    def scan(self) -> pl.LazyFrame:
        """Good records as a LazyFrame: every column String, plus RECORD_COL and LINE_COL."""
        # An empty field is "" in the copy, never null, so null handling
        # happens in one place (the null tokens), not in the reader.
        return pl.scan_parquet(self.read_path).with_columns(_ROW_ID_TYPES)

    def batches(self, batch_rows: int) -> Iterator[pl.DataFrame]:
        """Good records in file order, at most batch_rows at a time, with the
        same columns and types as scan(). Memory is bounded by batch_rows.

        Each batch is its own sliced scan of the copy. (pyarrow's
        ParquetFile.iter_batches looked like the obvious tool, but its memory
        grew with the file: 473 MiB over an 800 MB input, against 167 MiB
        for slices.)"""
        for offset in range(0, self.good_records, batch_rows):
            yield self.scan().slice(offset, batch_rows).collect()

    def scan_ragged(self) -> pl.LazyFrame:
        """Ragged and malformed records as rejects: _record_number,
        _line_number, _reasons, _raw (in record order)."""
        return pl.scan_csv(
            self.ragged_path,
            schema={
                "record": pl.UInt64,
                "line": pl.UInt64,
                "expected_fields": pl.String,
                "actual_fields": pl.String,
                "reason": pl.String,
                "raw": pl.String,
            },
            empty_string_is_null=False,
        ).select(
            pl.col("record").alias("_record_number"),
            pl.col("line").alias("_line_number"),
            pl.col("reason").alias("_reasons"),
            pl.col("raw").alias("_raw"),
        )

    def close(self) -> None:
        """Delete the temp files. Safe to call more than once."""
        remove_work_dir(self.work_dir)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


# --- temp files -----------------------------------------------------------
#
# On Windows a file can't be deleted while any handle to it is open (an
# antivirus scan, an editor, a reader that hasn't been closed yet). So
# deletion retries briefly, then warns loudly instead of failing silently,
# and tries once more when Python exits.

REMOVE_ATTEMPTS = 5
REMOVE_DELAY_SECONDS = 0.1
_leftovers: set[Path] = set()


def _try_remove(path: Path, attempts: int) -> bool:
    for attempt in range(1, attempts + 1):
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            return True
        except OSError:
            if attempt < attempts:
                time.sleep(REMOVE_DELAY_SECONDS * attempt)
            continue
        return True
    return False


def remove_work_dir(path: Path) -> None:
    """Delete a temp work dir; if a file in it is still open, warn and retry at exit."""
    if _try_remove(path, REMOVE_ATTEMPTS):
        _leftovers.discard(path)
        return
    _leftovers.add(path)
    warnings.warn(
        f"Couldn't delete neatload temp files in {path}: a file there is still open. "
        "Will retry when Python exits; if it's still there, delete it by hand.",
        ResourceWarning,
        stacklevel=2,
    )


@atexit.register
def remove_leftovers() -> None:
    """Last try for temp dirs that couldn't be deleted earlier."""
    for path in list(_leftovers):
        if _try_remove(path, 1):
            _leftovers.discard(path)


class _Reservoir:
    """Fixed-size uniform sample of a stream (Vitter/Li "Algorithm L").

    Draws a random number only when an item is taken, not once per item, so
    it stays cheap on files with millions of rows.
    """

    def __init__(self, size: int, seed: int) -> None:
        self.size = size
        self.items: list[tuple[int, list[str]]] = []
        self._rng = random.Random(seed)
        self._seen = 0
        self._w = 1.0
        self._next = 0

    def _uniform(self) -> float:
        """Uniform in (0, 1): log() of it is always defined."""
        while (u := self._rng.random()) == 0.0:
            pass
        return u

    def _advance(self) -> None:
        self._w *= math.exp(math.log(self._uniform()) / self.size)
        skip = math.floor(math.log(self._uniform()) / math.log1p(-self._w))
        self._next = self._seen + skip + 1

    def offer(self, key: int, item: list[str]) -> None:
        self._seen += 1
        if self._seen <= self.size:
            self.items.append((key, item))
            if self._seen == self.size:
                self._advance()
        elif self._seen == self._next:
            self.items[self._rng.randrange(self.size)] = (key, item)
            self._advance()

    def in_order(self) -> list[list[str]]:
        return [item for _, item in sorted(self.items, key=lambda pair: pair[0])]


def _strip_line_ending(raw: str) -> str:
    if raw.endswith("\r\n"):
        return raw[:-2]
    return raw[:-1] if raw.endswith(("\n", "\r")) else raw


BINARY_SNIFF_BYTES = 64 * 1024


def _detect_encoding(path: Path) -> str:
    """UTF-8 with or without BOM; refuse files that look binary (NUL bytes)."""
    with path.open("rb") as f:
        head = f.read(BINARY_SNIFF_BYTES)
    if b"\x00" in head:
        raise UnreadableInputError(
            f"{path.name} looks like a binary file, not a CSV (it contains NUL bytes). "
            "If it's a UTF-16 export, re-export it as UTF-8."
        )
    return "utf-8-sig" if head.startswith(codecs.BOM_UTF8) else "utf-8"


@dataclass(frozen=True)
class _Options:
    sample_rows: int
    seed: int
    max_ragged_kept: int


def prepass(
    path: Path,
    *,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    seed: int = DEFAULT_SEED,
    max_ragged_kept: int = DEFAULT_MAX_RAGGED_KEPT,
    temp_root: Path | None = None,
) -> PrepassResult:
    """Run the pre-pass over path. Raises UnreadableInputError (exit 3)."""
    path = Path(path)
    if not path.is_file():
        raise UnreadableInputError(
            f"Input file {str(path)!r} doesn't exist or isn't a file."
        )
    opts = _Options(sample_rows, seed, max_ragged_kept)
    work_dir = Path(tempfile.mkdtemp(prefix="neatload_", dir=temp_root))
    try:
        encoding = _detect_encoding(path)
        try:
            return _run(path, encoding, work_dir, opts)
        except UnicodeDecodeError as err:
            if encoding == "utf-8-sig":
                raise UnreadableInputError(
                    f"{path.name} starts with a UTF-8 BOM but isn't valid UTF-8 "
                    f"(byte {_bad_byte(err)}). Re-export it as UTF-8 from the source system."
                ) from err
        try:
            return _run(path, "cp1252", work_dir, opts)
        except UnicodeDecodeError as err:
            raise UnreadableInputError(
                f"Can't decode {path.name}: it isn't valid UTF-8 or cp1252 (byte "
                f"{_bad_byte(err)}). Check the file's encoding and re-export it as UTF-8."
            ) from err
    except BaseException:
        remove_work_dir(work_dir)
        raise


def _bad_byte(err: UnicodeDecodeError) -> str:
    return repr(err.object[err.start : err.start + 1])


def _run(path: Path, encoding: str, work_dir: Path, opts: _Options) -> PrepassResult:
    """One full pass in one encoding. A UnicodeDecodeError means: try the next one."""
    read_path = work_dir / "good.parquet"
    ragged_path = work_dir / "ragged.csv"
    try:
        with (
            path.open(encoding=encoding, newline="") as src,
            _ParquetCopy(read_path) as good_out,
            ragged_path.open("w", encoding="utf-8", newline="") as ragged_out,
        ):
            counts = _split_records(path, src, good_out, ragged_out, opts)
    except OSError as err:
        raise UnreadableInputError(f"Can't read {path}: {err.strerror or err}") from err
    return PrepassResult(
        source=path,
        encoding=encoding,
        read_path=read_path,
        ragged_path=ragged_path,
        work_dir=work_dir,
        **counts,
    )


class _ParquetCopy:
    """Collects good records and writes them as Parquet, COPY_BATCH_ROWS at a time."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._writer: pq.ParquetWriter | None = None
        self._schema: pa.Schema | None = None
        self._rows: list[list[str]] = []
        self._records: list[int] = []
        self._lines: list[int] = []
        self._batches = 0

    def start(self, columns: list[str]) -> None:
        self._schema = pa.schema(
            [pa.field(name, pa.string()) for name in columns]
            + [pa.field(RECORD_COL, pa.int64()), pa.field(LINE_COL, pa.int64())]
        )
        self._writer = pq.ParquetWriter(
            self.path, self._schema, compression=COPY_COMPRESSION
        )

    def add(self, fields: list[str], record: int, line: int) -> None:
        self._rows.append(fields)
        self._records.append(record)
        self._lines.append(line)
        if len(self._rows) >= COPY_BATCH_ROWS:
            self.flush()

    def flush(self) -> None:
        if self._writer is None or self._schema is None:
            return
        width = len(self._schema) - 2
        columns = list(zip(*self._rows, strict=True)) if self._rows else [()] * width
        arrays = [pa.array(col, pa.string()) for col in columns]
        arrays += [
            pa.array(self._records, pa.int64()),
            pa.array(self._lines, pa.int64()),
        ]
        self._writer.write_batch(
            pa.RecordBatch.from_arrays(arrays, schema=self._schema)
        )
        self._rows, self._records, self._lines = [], [], []
        self._batches += 1

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._writer is None:
            return
        try:
            if exc_type is None and (self._rows or self._batches == 0):
                self.flush()  # last batch; an empty one keeps a file with no rows valid
        finally:
            self._writer.close()  # always, so the file can be deleted or rewritten


def _split_records(
    path: Path, src: TextIO, good_out: _ParquetCopy, ragged_out: TextIO, opts: _Options
) -> dict[str, Any]:
    """Parse src record by record: good ones to good_out, ragged ones to ragged_out."""
    pending: list[str] = []  # physical lines of the record being parsed

    def tapped() -> Iterator[str]:
        for line in src:
            pending.append(line)
            yield line

    reader = csv.reader(tapped(), strict=True)
    ragged_writer = csv.writer(ragged_out, lineterminator="\n")
    ragged_writer.writerow(RAGGED_HEADER)

    header: list[str] | None = None
    expected = blank_lines = total = good = ragged_count = malformed = last_line = 0
    ragged: list[RaggedRecord] = []
    reservoir = _Reservoir(opts.sample_rows, opts.seed)

    while True:
        error = ""
        pending.clear()  # next(reader) fills it with this record's lines
        try:
            fields: list[str] | None = next(reader)
        except StopIteration:
            break
        except csv.Error as err:
            fields, error = None, str(err)
        start_line, last_line = last_line + 1, reader.line_num

        if fields == []:  # a blank line: no data, not a record
            blank_lines += 1
            continue
        if header is None:
            if fields is None:
                raise UnreadableInputError(
                    f"Can't parse the header of {path.name} on line {start_line}: {error}."
                )
            header, expected = fields, len(fields)
            good_out.start(normalize_headers(header))
            continue

        total += 1
        if fields is not None and len(fields) == expected:
            good += 1
            good_out.add(fields, total, start_line)
            reservoir.offer(total, fields)
            continue

        if fields is None:
            malformed += 1
            actual, reason = None, f"malformed quoting: {error}"
        else:
            actual, reason = (
                len(fields),
                f"expected {expected} fields, got {len(fields)}",
            )
        bad = RaggedRecord(
            total,
            start_line,
            expected,
            actual,
            _strip_line_ending("".join(pending)),
            reason,
        )
        ragged_count += 1
        ragged_writer.writerow(
            [bad.record, bad.line, expected, actual, reason, bad.raw]
        )
        if len(ragged) < opts.max_ragged_kept:
            ragged.append(bad)

    if header is None:
        raise UnreadableInputError(
            f"{path.name} is empty: no header row found. Check the export."
        )
    return {
        "header": header,
        "columns": normalize_headers(header),
        "total_records": total,
        "good_records": good,
        "ragged_count": ragged_count,
        "malformed_count": malformed,
        "ragged": ragged,
        "blank_lines": blank_lines,
        "sample": reservoir.in_order(),
    }
