# Changelog

All notable changes to neatload. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and neatload uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

First release: CSV to Parquet plus Postgres DDL.

### Added
- `neatload INPUT` turns a messy CSV into zstd-compressed Parquet, a
  `CREATE TABLE` statement (`.sql`, also printed to stdout) and a rejects
  file.
- Streaming pre-pass: detects the encoding (UTF-8, UTF-8 with BOM, cp1252),
  refuses binary and UTF-16 files, parses with Python's `csv` module in
  strict mode, and draws a fixed-seed sample from the whole file.
- Type sniffing per column (boolean, integer, decimal, date, timestamp,
  string) at a 98% match rate (`--min-match`), with near-miss warnings and
  `--strict-types`.
- Cleaning: null tokens, whitespace and non-breaking spaces, currency
  symbols and codes, thousands separators, `(x)` negatives, European
  decimals (`--decimal-sep`), mixed date formats with day/month order
  decided per column (`--date-order`), timezone-aware timestamps to UTC,
  lowercase emails. Leading zeros keep a column as text.
- Exact decimals: precision and scale come from the whole file, so nothing
  is rounded. A column needing more than 38 digits stops with exit 2.
- Rejects file (`_record_number`, `_line_number`, `_reasons`, `_raw`) for
  bad values, rows with the wrong field count and malformed quoting.
  Nothing is dropped silently.
- Postgres DDL: type mapping, `NOT NULL` from the loaded rows, identifiers
  quoted only when needed (Postgres 17 keyword lists) and capped at 63
  bytes, honest pg_parquet load hints.
- Plain-ASCII report on stderr with per-column cleanup counts and time per
  stage; `--report-json` writes it as JSON; `--quiet` turns it off.
- Atomic outputs (temp name, then rename), `--overwrite`, and exit codes 0
  to 4 for success, too many rejects, a decision needing a human, unreadable
  input and internal errors.
- Batched processing (`--batch-rows`, default 25,000): an 800 MB file runs
  in about 140 s with about 460 MiB peak memory on a 4-core laptop.
- `neatload --version`.
- Python library entry point: `neatload.to_parquet(NeatloadConfig(...))`.
- Supports Python 3.11-3.13; CI is set up for Linux and Windows. Polars is pinned to `>=2.2.0,<2.3`;
  a weekly CI job tests the newest Polars.
