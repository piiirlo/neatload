# neatload: project guide for Claude Code

## What we're building
`neatload` is an open-source Python CLI and library that takes messy vendor CSV (later JSON) files, sniffs the real column types, cleans the values, and writes compressed Parquet plus a `CREATE TABLE` DDL statement.

```
neatload orders_raw.csv --output clean_orders.parquet --sql-dialect postgres
```

The motivating story (use it in the README): "Company X" gets daily drops from Shopify, a warehouse and a delivery partner. Dates flip from ISO to `MM/DD/YYYY`, prices arrive as `"$45.00"`, emails come padded with spaces, and files grow to 800 MB. neatload sits between the raw drop and the warehouse.

## Core principle: never silently corrupt data
Crashing with a clear message beats loading wrong data. Every value either gets cleaned to the inferred type, becomes NULL because it was a known null token, or goes to the rejects file with a reason. Nothing is ever dropped or coerced without a trace.

## Stack
- Python 3.11+, managed with `uv` (src layout, `uv init --package`)
- Polars for all data processing; large files are processed in fixed-size batches (`--batch-rows`) so memory doesn't grow with the file
- PyArrow (via Polars) for Parquet
- Pydantic v2 for config and the schema contract only. Never validate row by row with Pydantic, it's far too slow.
- Typer for the CLI
- pytest + ruff for dev; GitHub Actions CI on ubuntu-latest and windows-latest, Python 3.11-3.13 (`.github/workflows/ci.yml`)
- GitHub Actions are pinned to exact versions (e.g. `astral-sh/setup-uv@v10.4.2`: setup-uv publishes no floating major tag like `v10`, so `@v10` fails every job). `.github/dependabot.yml` bumps them weekly through PRs, and updates `uv.lock` the same way.
- **Polars is pinned below the next minor version** (`polars>=2.2.0,<2.3` in pyproject.toml) because `write.sink_batches` uses `polars.io.plugins.register_io_source`, which Polars marks unstable. `.github/workflows/polars-latest.yml` runs weekly (Mondays) and on demand: it installs the newest Polars, ignoring the bound, and runs the tests on ubuntu. When it passes on a new minor, raise the bound (and relock); when it fails, fix neatload before raising it. Never drop the upper bound.

Don't add other dependencies without asking.

## Layout
```
src/neatload/
  __init__.py      # public API: to_parquet() only for now (plus its NeatloadConfig and RunReport types); profile() comes in v0.4. No clean(): it would shadow the clean module
  cli.py           # Typer app, exit codes, argument parsing only
  pipeline.py      # to_parquet(config): one run start to finish (what the CLI calls)
  models.py        # Pydantic: ColumnSpec, TableSchema, NeatloadConfig, RunReport
  errors.py        # exceptions carrying their CLI exit code (AmbiguityError = 2, unreadable = 3)
  io.py            # streaming pre-pass: encoding, record counting, ragged rows, sample
  sniff.py         # type inference from a sample, returns TableSchema
  rules.py         # null tokens, regexes, date format candidates, money parsing
  clean.py         # builds Polars expressions from a TableSchema
  validate.py      # full-file cast check, splits good rows from rejects
  write.py         # atomic outputs, overwrite check, Parquet sink (validate.py runs the sinks)
  ddl/
    base.py        # Dialect interface: type mapping + identifier quoting, .sql layout
    postgres.py
  report.py        # human-readable summary printed at the end
tests/
  fixtures/make_fixtures.py   # generates the nasty test files (committed output too)
  fixtures/data/              # generated files
  golden/                     # expected outputs, e.g. the Company X .sql
  test_*.py
```

## Pipeline
1. **Read (pre-pass, `io.py`)**: one streaming pass, line by line, never the whole file in memory. A file with NUL bytes in its first 64 KB is binary (or UTF-16): exit 3. Detect encoding (UTF-8, UTF-8 with BOM, fall back to cp1252: a non-UTF-8 byte restarts the pass as cp1252). Python's `csv` module (strict mode) is the only parser that decides what a record is, so quoted delimiters, quoted newlines and escaped quotes count correctly, and bad quoting goes to rejects as `malformed quoting: ...` instead of being guessed. Blank lines are skipped and counted, not records. The pass draws a fixed-seed reservoir sample of `--sample-rows` records from the **whole** file (reproducible runs, catches format changes near the end), and writes the good records to a normalized temp copy: Parquet (lz4), clean column names, every value a string, plus int64 `__record` and `__line` columns, written through pyarrow's `ParquetWriter` in batches of 100,000 rows (`io.COPY_BATCH_ROWS`). Writing Parquet is much cheaper than re-serializing every row as CSV (pre-pass on 800 MB: 229 s -> 75 s), and Polars reads it in bounded pieces (its CSV reader's memory grew with the file). Why a copy instead of scanning the original: Polars and the `csv` module disagree on some inputs (`\r`-only line endings, a quote right after a closing quote, short rows padded with nulls, blank lines read as all-null rows), and any disagreement would shift record numbers silently. The cost is a temp file (about 43% of the input's size with lz4). Always use the pre-pass result as a context manager: the temp copy is deleted on exit, including when the run fails. On Windows a file that's still open can't be deleted, so deletion retries, then emits a `ResourceWarning` naming the folder and tries once more at exit; never `ignore_errors=True` silently. Our sniffer decides types, not Polars.
   **Row identity in rejects**: every reject carries its **record number** (1-based, header and blank lines excluded) and the **line number** where the record starts (1-based, header is line 1). They differ once a quoted field spans lines, so the report and rejects file always show both.
   **Ragged rows**: a row with fewer or more fields than the header goes to rejects with reason `expected N fields, got M`. Never pad a short row with nulls or truncate a long one. Field counting must respect CSV quoting (a quoted field can contain the delimiter or a newline). How it's done is decided in `io.py`, and it must stay memory-safe on big files (streaming, never the whole file in RAM).
2. **Normalize headers**: strip, lowercase, snake_case, replace junk characters, dedupe (`price`, `price_2`). Keep a mapping original -> clean for the report. Names are capped at 63 bytes (Postgres silently cuts longer identifiers, so two long names could collide): a cut name keeps a readable prefix plus `_` and 8 hex chars of a SHA-1 of the raw header, dedupe runs after cutting and keeps the suffix within 63 bytes, and the rename shows in the report. The table name gets the same cap.
3. **Sniff** (on a sample, default 10,000 rows, `--sample-rows`): for each column, strip whitespace, treat null tokens as NULL, then try types in this order and pick the first one that fits: boolean -> integer -> decimal -> date -> timestamp -> string. A type "fits" if at least 98% of non-null sample values parse (`--min-match`, configurable). Below that, the column is string.
   **Near-miss warning**: if a column fails `--min-match` for a stricter type but at least 80% of its non-null sample values match that type, it stays string, but `RunReport.warnings` gets an entry naming the column, the type it almost was, the match rate, and up to 3 example values that didn't match. `--strict-types` turns near-miss warnings into exit code 2.
4. **Clean + validate** (whole file, in batches): `clean.py` turns each column into its cleaned text (NBSP -> space, strip, null tokens -> NULL) and then its typed value; every Polars expression mirrors a pure function in `rules.py`, and parity tests hold them to the same answers. `validate.py` casts with `strict=False`. A value that was non-null before the cast (cleaned text) and null after it is a failed value, and a row with any failed value is rejected whole. Good rows keep their original order and go to Parquet. The work runs in batches of `--batch-rows` rows (default 25,000; `PrepassResult.batches` reads each one as a Polars slice of the copy, not pyarrow's `iter_batches`, whose memory grew with the file). For each batch, the rejects, the good-row stats (null count per column for `NOT NULL`, min/max for numeric, date and timestamp columns, cleanup counts) and the good rows come out of one `pl.collect_all`, so each batch is cleaned once. The batch loop is a Python generator (`validate._good_batches`) that Polars' streaming `sink_parquet` pulls from through `register_io_source` (`write.sink_batches`): each pull appends that batch's rejects to the one rejects CSV (its cast failures merged with the ragged records whose record numbers fall in the batch, so the file stays sorted), adds its stats (summed or min/max-ed), and yields its good rows. One pass, no part files. Memory is capped by the batch size: peak working set 377 MiB on a 50 MB file and 427 MiB on an 800 MB one (the decimal pass creeps the same way, so the small rise looks like allocator growth, not rows being kept). Bigger batches cost memory (50,000 rows: 413 -> 500 MiB) for little speed. Results must not depend on the batch size: tests compare `--batch-rows 1, 2, 7` against one batch, and every fixture is checked byte-identical at 7-row batches.
   **Rejects file** (`<output_stem>_rejects.csv`, UTF-8, one file for cast failures, ragged rows and malformed quoting, sorted by `_record_number`):
   - `_record_number`, `_line_number`: as above.
   - `_reasons`: every failure in the row, joined with ` | `, each like `price: 'twelve dollars' is not a valid decimal` (the value shown is the cleaned text, in single quotes so the file stays readable in a terminal; it's not escaped, so a value containing `'` shows as-is). Ragged rows say `expected N fields, got M`; bad quoting says `malformed quoting: ...`.
   - `_raw`: the original record as CSV, so it can be fixed and reloaded. For cast failures it's the original field values re-serialized (quoted only where needed); for ragged and malformed records it's the exact original text.
   `--strict-types` with any near-miss warning stops right after sniffing (exit 2) and writes nothing.
5. **Write (`write.py`)**: Parquet with zstd compression, column statistics on, 122,880 rows per row group, in row groups of exactly 122,880 rows whatever the batch size, written by Polars' `sink_parquet` (not pyarrow's `ParquetWriter`: its defaults, dictionary encoding on every column and decimals as 16-byte binary, made the file 2.5x bigger), so an 800 MB file never has to fit in RAM. Outputs: `<output>.parquet` (default: INPUT's stem + `.parquet` next to the input), `<output_stem>_rejects.csv` (or `--rejects`), `<output_stem>.sql`, and `--report-json PATH` if given.
   - **Atomic**: every output is written to a hidden temp name in the same folder and renamed into place only after the whole run succeeds. A crash never leaves a partial file under a final name, and temp files are deleted.
   - **Overwrite**: if any output already exists, refuse with exit 2 before doing any work, unless `--overwrite`.
   - **Zero rejects**: no rejects file is created; a stale one from an earlier run is deleted (only possible with `--overwrite`).
   - An output path equal to the input, or two outputs on the same path, is a config error (exit 2).
6. **DDL (`ddl/`)**: write `<output_stem>.sql` and print the same text to stdout. Layout: header comment (neatload version, source file name, generation time in UTC, row count), the `CREATE TABLE`, then load-hint comments. Comments are plain ASCII (non-ASCII is backslash-escaped).
7. **Report (`report.py`)**: to stderr, plain ASCII only (Windows consoles; data values are backslash-escaped): input, encoding, rows read/written/rejected (with %), cast failures vs ragged rows vs bad quoting, blank lines skipped, output paths, table name, time taken; header renames; per column: type (and semantic type, date order), null count, and only the cleanups that actually changed at least one loaded value, with counts (e.g. `currency removed: 380, (x) -> -x: 2, nulls from tokens: 5`). Steps applied to every column (trim, null tokens) are stated once above the table. The counts are cheap flags (`clean.cleanup_exprs`) summed in validate's single pass over the good rows, and are in `--report-json` as `cleaning`; near-miss warnings. `--quiet` silences it (not errors). `--report-json PATH` writes the same `RunReport` as JSON (`schema` key for the schema).

## Cleaning rules (rules.py)
- **Null tokens** (case-insensitive, after strip): `""`, `na`, `n/a`, `null`, `none`, `nan`, `-`, `--`, `#n/a`. Configurable.
- **Whitespace**: strip every string value. Also replace non-breaking spaces (U+00A0) with normal spaces first.
- **Emails**: a string column where ≥98% of values match a simple email regex is tagged `semantic_type="email"` and lowercased. Lowercasing only happens for detected email columns.
- **Booleans**: true/false, yes/no, y/n, t/f, 1/0. 1/0 count as booleans only in a column that also has boolean words; a column of nothing but 1/0 is in doubt, so it's integer.
- **Integers**: optional sign, optional thousands separators. Leading zeros (zip codes, IDs like `00123`) mean it stays a STRING. Never strip leading zeros.
- **Decimals / money**: strip currency symbols (`$ € £ ¥` and codes like `USD`), thousands separators, parentheses meaning negative `(45.00)`. Whitespace between a currency symbol/code and the number is allowed on either side (`$ 19.99`, `19.99 $`, `USD 19.99`). Whitespace inside the number itself (`1 234.50`) is not. Store as Polars `Decimal`, never float. Precision and scale come from the **full file**, not the sample: right before casting, an aggregation over each decimal column's cleaned number text (a running max over the batches; the error example is the first widest value, as in a single pass) finds the most integer digits and the most fractional digits; scale = most fractional digits, precision = integer digits + scale + 4 headroom, capped at 38. (A Polars cast to a narrower Decimal rounds, so a sample-based scale would silently change values.) If a column needs more than 38 digits, exit 2 with a message naming the column and showing the widest values.
- **Decimal separator**: `--decimal-sep auto|.|,`. In auto mode, `1.234,50` style is detected per column. If a column is truly ambiguous (only values like `1,234`), stop and ask for the flag. Don't guess.
- **Dates**: candidate formats include ISO `%Y-%m-%d`, `%m/%d/%Y`, `%d/%m/%Y`, `%Y/%m/%d`, `%m-%d-%Y`, `%d-%m-%Y`, `%m.%d.%Y`, `%d.%m.%Y`, `%b %d %Y`, `%d %b %Y`. A column can mix formats (ISO and slash dates in the same column is the classic Monday problem), so we try formats in order and coalesce.
- **Unpadded dates**: parts without zero padding (`1/5/2024`, `1-5-2024`, `1.5.2024`) are valid for slash, dash and dot formats. Don't rely on the parser being lenient: if it isn't, zero-pad the parts before parsing.
- **Day/month order is decided per column, not per value**, for every year-last format: slash, dash and dot (US vendors send `12-11-2026` with dashes). Year-first formats (`2024-01-05`, `2024/01/05`) are unaffected. If any year-last value has a first part > 12, the column is day-first. If any has a second part > 12, it's month-first. If both happen, that's an error. If neither happens (everything ≤ 12), the column is **ambiguous**: exit with code 2 and a message telling the user to pass `--date-order mdy` or `--date-order dmy`. Never guess.
- **Timestamps**: ISO 8601 with or without `T`, optional timezone. Timezone-aware values are converted to UTC. Naive ones stay naive. Record which it was in ColumnSpec.
- Output dates are always real Date types, which show up as `YYYY-MM-DD`.

## DDL
- Dialect interface in `ddl/base.py`: `map_type(ColumnSpec) -> str`, `quote_ident(name) -> str`, `create_table(TableSchema, table_name) -> str`.
- Postgres mapping: Int64 -> BIGINT, Decimal(p,s) -> NUMERIC(p,s), Date -> DATE, naive timestamp -> TIMESTAMP, UTC timestamp -> TIMESTAMPTZ, Boolean -> BOOLEAN, String -> TEXT.
- `NOT NULL` when the column has zero nulls across all loaded (good) rows and there was at least one row.
- Identifiers are quoted only when needed: names that aren't plain lowercase snake_case (`[a-z_][a-z0-9_]*`), and Postgres reserved and type/function-name keywords (the `RESERVED_KEYWORD` and `TYPE_FUNC_NAME_KEYWORD` lists from Postgres 17 `kwlist.h`, e.g. `order`, `user`, `group`, `left`). Other keywords such as `between` or `time` are valid column names and stay bare.
- Load hints are honest: Postgres can't read Parquet natively. Show the pg_parquet form `COPY tbl FROM '/path/on/db/server/x.parquet' WITH (format 'parquet')`, say it needs the pg_parquet extension, that the path is on the database server, and point to its README for setup and privileges. Don't claim specifics we haven't verified.
- Table name defaults to the cleaned output file stem; `--table-name` overrides.
- v0.1 is Postgres only. Snowflake and BigQuery come later through the same interface.

## CLI
```
neatload INPUT [--output PATH] [--sql-dialect postgres] [--table-name NAME]
               [--date-order auto|mdy|dmy|ymd] [--decimal-sep auto|.|,]
               [--sample-rows 10000] [--batch-rows 25000] [--min-match 0.98]
               [--max-reject-rate 0.01] [--rejects PATH] [--strict-types] [--quiet]
               [--overwrite] [--report-json PATH]
```
- **stdout carries only SQL** (the `.sql` file's text), so `neatload x.csv > x.sql` works. Everything else goes to stderr.
- Errors print one line, `neatload: error: <message>`, to stderr. No traceback unless `NEATLOAD_DEBUG=1` (then the exception propagates).
- `cli.py` stays thin: parse args, build `NeatloadConfig` (pydantic errors become exit 2 naming the flag), call `pipeline.to_parquet`, map errors to exit codes.
Exit codes: `0` success. `1` the reject rate went over `--max-reject-rate` (files are still written so people can inspect them). `2` config error or ambiguity that needs a human decision (dates, decimal separator), or a near-miss warning under `--strict-types`. `3` unreadable input (missing, binary, undecodable). `4` unexpected internal error (a bug; rerun with `NEATLOAD_DEBUG=1`).

## Coding rules
- Tests come first. For any new rule, add a failing test against a fixture, then make it pass.
- Before saying a task is done, run `uv run pytest` and `uv run ruff check .` and `uv run ruff format --check .` and make sure they all pass.
- Use `pathlib` everywhere. The main dev machine is Windows, so never hardcode `/` paths, and open text files with explicit `encoding=` and `newline=""`.
- Keep Polars lazy end to end where possible. Don't call `.collect()` on the full dataset except in tests.
- Type hints everywhere. Small, pure functions in `rules.py` and `sniff.py` so they're easy to unit test.
- Error messages are written for a tired data engineer at 6 AM: say which column, show an example bad value, say what to do.

## Shell
The developer uses PowerShell on Windows. When suggesting commands, use PowerShell syntax (`$env:VAR = "x"`, backtick line continuation, `;` to chain commands in Windows PowerShell 5.1).

## Backlog
Measured but deferred work (performance options with their numbers and risks) lives in `docs/BACKLOG.md`. Read it before optimizing.

## Roadmap (don't build ahead of the current milestone)
- **v0.1**: CSV -> Parquet + Postgres DDL, rejects file, report, CI.
- **v0.2**: Schema contracts and drift detection. Save `schema.json` from a run, then use `--contract schema.json` to compare later files and report changed or new columns before loading.
- **v0.3**: JSON / NDJSON input (flatten nested objects one level), Snowflake + BigQuery dialects, `--partition-by` (hive-style folders).
- **v0.4**: `neatload profile` subcommand (profile only, no output), publish to PyPI.