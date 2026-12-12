# Backlog

Work that was measured and deliberately deferred. Each entry has the numbers
it was based on, what it should gain, and how it could break the core rule
(never silently corrupt data). Re-measure before starting: the code has
moved since some of these numbers were taken, and each entry says which
version they come from.

## Where v0.1 stands

Benchmark: `scripts/make_big_file.py` (800.1 MB, 10,220,000 records, 0.1%
bad rows, quoted multi-line fields), on an Intel Core i7-8665U (4 cores,
8 threads), 16 GB RAM, NVMe SSD, Windows 11, Python 3.12, Polars 2.2.0.

| stage | time | peak memory (in-process) |
| --- | --- | --- |
| pre-pass | 75 s | 177 MiB |
| sniff | 1 s | |
| decimal pass | 13 s | 306 MiB |
| validate+write | 51 s | 427 MiB |
| **total** | **142 s** | 456 MiB for the whole process tree |

The pre-pass is now more than half the run, and it runs on one core. The two
entries below are both about it.

---

## 1. Parallel pre-pass

**Idea.** Split the input into byte ranges at record boundaries, parse the
ranges in worker processes (Python's `csv` module, unchanged), and write
one Parquet part of the temp copy per range. `PrepassResult.scan()` already
reads Parquet, and `pl.scan_parquet` takes a list of parts.

**Numbers.** Pre-pass: 75 s of 142 s on the 800 MB file, on one of 8 logical
cores. Reading the CSV with `csv.reader` alone (no copy, no sampling) took
3.5 s of a 12.4 s pre-pass on a 43 MB slice. That profile predates the
Parquet copy, so the parse-to-overhead split needs re-profiling first.

**Expected gain.** An estimate, not a measurement: with 4 physical cores,
the pre-pass could drop from 75 s to about 20-25 s, so the total from about
142 s to about 90 s. Process start-up on Windows (spawn) and merging
per-range results eat into it, so measure on a prototype before committing.

**Correctness risks** (each needs a test before this ships):
- **Record boundaries.** A newline ends a record only outside quotes. In
  well-formed CSV that's "the number of `"` before it is even", which a
  fast byte scan can find. After malformed quoting (an unbalanced quote)
  the parity flips for the rest of the file, and the parallel split would
  disagree with the serial parser about where records start. Records
  would shift silently: exactly what the pre-pass exists to prevent. A
  worker that sees malformed quoting, or whose range doesn't start in the
  state the split assumed, must make the whole run fall back to the
  serial pre-pass.
- **Record and line numbers.** Every range has to know how many records,
  blank lines and physical lines came before it. That means a counting pass
  or a renumbering step after the workers finish; an off-by-one here puts
  the wrong numbers in the rejects file.
- **Line endings.** Boundaries must follow the same rules as the `csv`
  module for `\r\n`, `\n` and old-Mac `\r`-only files.
- **Encoding.** Splitting at newline bytes never cuts a UTF-8 or cp1252
  character, but the cp1252 fallback (restart on the first bad byte) must
  still restart the whole file, and the BOM only exists in the first range.
- **Reproducible sample.** The reservoir sample is fixed-seed and
  order-dependent. Per-range reservoirs give a different sample from the
  serial one. A chunk-independent scheme (keep the k records with the
  smallest hash of (seed, record number)) is deterministic, but it changes
  which rows are sampled, so sniffing results could change on borderline
  files. Re-run the sniff tests, and treat any changed result as a
  behaviour change to review, not noise.
- **Memory.** Each worker holds a 100,000-row batch of Python lists (about
  120 MiB in the current pre-pass). Eight workers could go past the 500 MB
  budget, so cap the workers or shrink their batches.
- **Proof.** The output (Parquet data, rejects bytes, report counts) must
  be byte-identical to the serial pre-pass on every fixture, on the
  generated big files, and on fuzzed CSV with bad quoting. Keep the serial
  path as the reference implementation.

---

## 2. Drop the per-line generator in the pre-pass (leftover of option 2)

**Idea.** `io._split_records` passes every physical line through a Python
generator (`tapped`) and a list, only so the raw text of a bad record can
be rebuilt for the rejects file. Feed `csv.reader` straight from the file,
remember each record's start line (`reader.line_num`), and rebuild the raw
text only for ragged and malformed records, by re-reading their line ranges
from the source afterwards.

The other half of the old option 2, writing the temp copy faster, is done:
the copy is batched Parquet now, and the pre-pass went from 229 s to 75 s.

**Numbers.** cProfile on a 43 MB slice, taken while the copy was still CSV:
`tapped` was 2.4 s cumulative of 18.9 s profiled (about 13%), plus about
1 s in the per-record `pending.clear()` and `append()`. Re-profile on the
current code before starting.

**Expected gain.** An estimate: 10-20% of the pre-pass, about 8-15 s of the
75 s on the 800 MB file. It combines with entry 1 (each worker gets
faster).

**Correctness risks:**
- **Raw text must stay byte-exact**: the same line endings (`\r\n`, `\n`,
  `\r`), the original encoding decoded the same way, no BOM on line 1, and
  quoted newlines inside the record. Existing tests on `_raw` cover this;
  run them against cp1252, BOM and old-Mac fixtures.
- **Malformed quoting**: when the `csv` module raises mid-record, the line
  range it consumed must be exactly the record's lines, neither more nor
  fewer. Test with a bad quote at the end of the file and in the middle.
- **Second read cost**: a file where most records are ragged would be read
  twice. That's fine for correctness, but measure it.

---

## Considered and rejected

- **Decimal scale from the sample, checked afterwards** (skips the 13 s
  decimal pass): it brings back the silent-rounding risk the full-file pass
  removed. Not worth it.
- **pyarrow `ParquetWriter` for the output**: its defaults (dictionary
  encoding everywhere, decimals as 16-byte binary) made the file 2.5x bigger
  (105 MB against 41.9 MB). The output is written by Polars' `sink_parquet`.
- **pyarrow `ParquetFile.iter_batches` to read the copy**: its memory grew
  with the file (473 MiB over the 800 MB copy, even discarding batches).
  Batches are Polars slices instead (167 MiB).
- **Polars streaming engine per batch**: no memory gain (1,049 MiB against
  836 MiB on one 660,000-row batch).
