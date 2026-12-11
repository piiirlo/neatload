"""Tests for neatload.io: the streaming pre-pass."""

import sys
from pathlib import Path

import polars as pl
import pytest

import neatload.io as neatload_io
from neatload.errors import UnreadableInputError
from neatload.io import LINE_COL, RECORD_COL, prepass
from tests.fixtures.expected import (
    EXPECTED,
    EXPECTED_HEADER_MAP,
    EXPECTED_REJECTS,
    EXPECTED_ROW_COUNTS,
)
from tests.fixtures.load import read_rows
from tests.fixtures.make_fixtures import DATA_DIR


def _write(tmp_path: Path, data: bytes, name: str = "in.csv") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


# --- every fixture --------------------------------------------------------


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_fixture_header_and_counts(name: str) -> None:
    with prepass(DATA_DIR / name) as result:
        raw_header = list(EXPECTED_HEADER_MAP.get(name, EXPECTED[name]))
        assert result.header == raw_header
        assert result.columns == list(EXPECTED[name])
        assert result.good_records == len(result.sample)  # all fixtures < 10,000 rows
        assert result.total_records == result.good_records + result.ragged_count
        # io only rejects ragged rows; cast failures are validate.py's job.
        io_rejects = 2 if name == "ragged_rows.csv" else 0
        assert result.ragged_count == io_rejects
        expected_good = EXPECTED_ROW_COUNTS[name] + len(EXPECTED_REJECTS.get(name, {}))
        assert result.good_records == expected_good - io_rejects


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_fixture_scans_as_all_strings(name: str) -> None:
    with prepass(DATA_DIR / name) as result:
        df = result.scan().collect()
        data_cols = [c for c in df.columns if c not in (RECORD_COL, LINE_COL)]
        assert data_cols == list(EXPECTED[name])
        assert all(df[c].dtype == pl.String for c in data_cols)
        assert df.height == result.good_records


# --- encodings ------------------------------------------------------------


def test_utf8_bom_is_stripped() -> None:
    with prepass(DATA_DIR / "utf8_bom.csv") as result:
        assert result.encoding == "utf-8-sig"
        assert result.header[0] == "id"
        assert result.scan().collect()["name"].to_list() == ["Zoë", "plain", "Ångström"]


def test_cp1252_is_transcoded() -> None:
    with prepass(DATA_DIR / "cp1252.csv") as result:
        assert result.encoding == "cp1252"
        names = result.scan().collect()["name"].to_list()
        assert names == ["café", "naïve", "price in €", "“smart quotes”"]


def test_plain_utf8() -> None:
    with prepass(DATA_DIR / "zip_codes.csv") as result:
        assert result.encoding == "utf-8"
        assert result.scan().collect()["zip"].to_list()[:2] == ["02134", "00501"]


def test_late_cp1252_byte_restarts_as_cp1252(tmp_path: Path) -> None:
    rows = b"".join(b"%d,plain\n" % i for i in range(1, 50_001))
    path = _write(tmp_path, b"id,name\n" + rows + b"50001,caf\xe9\n")
    with prepass(path) as result:
        assert result.encoding == "cp1252"
        assert result.good_records == 50_001
        assert result.scan().collect()["name"][-1] == "café"


def test_undecodable_file_exits_3(tmp_path: Path) -> None:
    # 0x81 is invalid UTF-8 and undefined in cp1252.
    path = _write(tmp_path, b"id,name\n1,\x81\n")
    with pytest.raises(UnreadableInputError, match="encoding") as exc:
        prepass(path)
    assert exc.value.exit_code == 3


def test_bom_file_with_bad_utf8_is_unreadable(tmp_path: Path) -> None:
    path = _write(tmp_path, b"\xef\xbb\xbfid,name\n1,caf\xe9\n")
    with pytest.raises(UnreadableInputError, match="BOM"):
        prepass(path)


@pytest.mark.parametrize("data", [b"", b"\n\n", b"\r\n"])
def test_empty_or_headerless_file_exits_3(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(UnreadableInputError, match="header"):
        prepass(_write(tmp_path, data))


def test_missing_file_exits_3(tmp_path: Path) -> None:
    with pytest.raises(UnreadableInputError, match="nope.csv"):
        prepass(tmp_path / "nope.csv")


# --- line endings ---------------------------------------------------------


def test_crlf_values_have_no_carriage_returns() -> None:
    with prepass(DATA_DIR / "crlf.csv") as result:
        df = result.scan().collect()
        assert df["quantity"].to_list() == ["3", "7", "0", "12"]


def test_cr_only_line_endings(tmp_path: Path) -> None:
    path = _write(tmp_path, b"id,name\r1,a\r2,b\r")
    with prepass(path) as result:
        df = result.scan().collect()
        assert df["name"].to_list() == ["a", "b"]
        assert df[LINE_COL].to_list() == [2, 3]


# --- ragged rows, record and line numbers ---------------------------------


def test_ragged_fixture_records() -> None:
    with prepass(DATA_DIR / "ragged_rows.csv") as result:
        by_record = {str(r.record): r for r in result.ragged}
        expected = EXPECTED_REJECTS["ragged_rows.csv"]
        assert {k: r.reason for k, r in by_record.items()} == expected
        short, long_ = by_record["4"], by_record["5"]
        # record 3 spans lines 4-5, so record 4 starts on line 6
        assert (short.line, short.expected, short.actual, short.raw) == (
            6,
            3,
            2,
            "4,delta",
        )
        assert (long_.line, long_.actual, long_.raw) == (7, 4, "5,epsilon,2,extra")


def test_ragged_rows_excluded_and_quoted_fields_intact() -> None:
    with prepass(DATA_DIR / "ragged_rows.csv") as result:
        df = result.scan().collect()
        assert df[RECORD_COL].to_list() == [1, 2, 3, 6, 7, 8]
        assert df[LINE_COL].to_list() == [2, 3, 4, 8, 9, 10]
        names = df["name"].to_list()
        assert names[1] == "beta, the second"
        assert names[2] == "gamma\nspans two lines"
        assert names[3] == 'zeta "z" six'


def test_ragged_file_lists_every_ragged_record() -> None:
    with prepass(DATA_DIR / "ragged_rows.csv") as result:
        ragged = pl.read_csv(result.ragged_path, infer_schema=False)
        assert ragged["record"].to_list() == ["4", "5"]
        assert ragged["reason"].to_list() == [
            "expected 3 fields, got 2",
            "expected 3 fields, got 4",
        ]
        assert ragged["raw"].to_list() == ["4,delta", "5,epsilon,2,extra"]


def test_ragged_list_in_memory_is_capped(tmp_path: Path) -> None:
    rows = b"".join(b"%d\n" % i for i in range(1, 2_001))  # every row is short
    with prepass(_write(tmp_path, b"id,name\n" + rows), max_ragged_kept=100) as result:
        assert result.ragged_count == 2_000
        assert len(result.ragged) == 100
        assert pl.read_csv(result.ragged_path, infer_schema=False).height == 2_000


def test_blank_lines_are_skipped_not_records(tmp_path: Path) -> None:
    path = _write(tmp_path, b"id,name\n1,a\n\n2,b\n\n")
    with prepass(path) as result:
        assert result.blank_lines == 2
        assert result.total_records == 2
        df = result.scan().collect()
        assert df[RECORD_COL].to_list() == [1, 2]
        assert df[LINE_COL].to_list() == [2, 4]


def test_malformed_quoting_is_rejected_not_guessed(tmp_path: Path) -> None:
    path = _write(tmp_path, b'id,name,q\n1,ok,3\n2,"x"y,7\n3,fine,5\n')
    with prepass(path) as result:
        (bad,) = result.ragged
        assert (bad.record, bad.line, bad.actual) == (2, 3, None)
        assert "malformed" in bad.reason and bad.raw == '2,"x"y,7'
        assert result.scan().collect()["name"].to_list() == ["ok", "fine"]


def test_quote_inside_unquoted_field_is_kept(tmp_path: Path) -> None:
    path = _write(tmp_path, b'id,size\n1,12" pipe\n')
    with prepass(path) as result:
        assert result.scan().collect()["size"].to_list() == ['12" pipe']


def test_empty_values_stay_empty_strings(tmp_path: Path) -> None:
    # Null handling is the sniffer's job (null tokens), not the reader's.
    path = _write(tmp_path, b'id,name\n1,\n2,""\n')
    with prepass(path) as result:
        assert result.scan().collect()["name"].to_list() == ["", ""]


def test_duplicate_raw_headers_get_clean_names(tmp_path: Path) -> None:
    path = _write(tmp_path, b"price,price,Price ($)\n1,2,3\n")
    with prepass(path) as result:
        assert result.header == ["price", "price", "Price ($)"]
        assert result.columns == ["price", "price_2", "price_3"]


# --- reservoir sample -----------------------------------------------------


def _numbers_file(tmp_path: Path, n: int) -> Path:
    rows = b"".join(b"%d,%d\n" % (i, i * 2) for i in range(1, n + 1))
    return _write(tmp_path, b"id,double\n" + rows)


def test_sample_is_whole_file_size_capped_and_reproducible(tmp_path: Path) -> None:
    path = _numbers_file(tmp_path, 20_000)
    with prepass(path, sample_rows=1_000) as a, prepass(path, sample_rows=1_000) as b:
        assert len(a.sample) == 1_000
        assert a.sample == b.sample
        ids = [int(row[0]) for row in a.sample]
        assert ids == sorted(ids)  # kept in file order
        assert max(ids) > 19_000  # reaches the end of the file
        assert min(ids) < 1_000


def test_different_seed_gives_different_sample(tmp_path: Path) -> None:
    path = _numbers_file(tmp_path, 5_000)
    with (
        prepass(path, sample_rows=100) as a,
        prepass(path, sample_rows=100, seed=7) as b,
    ):
        assert a.sample != b.sample


def test_sample_never_contains_ragged_rows() -> None:
    with prepass(DATA_DIR / "ragged_rows.csv") as result:
        assert [row[0] for row in result.sample] == ["1", "2", "3", "6", "7", "8"]
        assert all(len(row) == 3 for row in result.sample)


def test_sample_matches_raw_values() -> None:
    _, *rows = read_rows("emails_messy.csv")
    with prepass(DATA_DIR / "emails_messy.csv") as result:
        assert result.sample == rows  # untouched: no strip, no lowercase


# --- temp files -----------------------------------------------------------


def test_temp_files_removed_on_close() -> None:
    with prepass(DATA_DIR / "crlf.csv") as result:
        work_dir = result.work_dir
        assert result.read_path.exists()
    assert not work_dir.exists()


def test_temp_files_removed_on_failure(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(UnreadableInputError):
        prepass(_write(tmp_path, b"id\n\x81\n"), temp_root=work)
    assert list(work.iterdir()) == []


def test_blank_lines_before_header_are_skipped(tmp_path: Path) -> None:
    with prepass(_write(tmp_path, b"\n\nid,name\n1,a\n")) as result:
        assert result.header == ["id", "name"]
        assert result.blank_lines == 2
        assert result.scan().collect()[LINE_COL].to_list() == [4]


def test_temp_files_removed_when_run_fails_after_reading() -> None:
    with (
        pytest.raises(RuntimeError),
        prepass(DATA_DIR / "company_x_orders.csv") as result,
    ):
        work_dir = result.work_dir
        result.scan().collect()  # Polars has read the copy
        raise RuntimeError("something later in the run failed")
    assert not work_dir.exists()


def test_temp_files_removed_when_neatload_error_mid_run(tmp_path: Path) -> None:
    from neatload.clean import DecimalTooWideError, resolve_decimal_types
    from neatload.models import NeatloadConfig
    from neatload.rules import NULL_TOKENS
    from neatload.sniff import sniff

    path = _write(tmp_path, b"id,price\n1,1.5\n2," + b"9" * 40 + b"\n")
    with pytest.raises(DecimalTooWideError), prepass(path) as result:
        work_dir = result.work_dir
        schema = sniff(
            result.header, result.sample, NeatloadConfig(input_path=path)
        ).schema
        resolve_decimal_types(result.scan(), schema, NULL_TOKENS)
    assert not work_dir.exists()


def test_close_is_idempotent() -> None:
    result = prepass(DATA_DIR / "crlf.csv")
    result.close()
    result.close()
    assert not result.work_dir.exists()


@pytest.mark.skipif(
    sys.platform != "win32", reason="only Windows refuses to delete open files"
)
def test_open_file_on_windows_warns_then_is_removed_at_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(neatload_io, "REMOVE_DELAY_SECONDS", 0.01)
    result = prepass(DATA_DIR / "crlf.csv")
    handle = result.read_path.open("rb")  # e.g. an editor or antivirus holding it
    try:
        with pytest.warns(ResourceWarning, match="still open"):
            result.close()
        assert result.work_dir.exists()
    finally:
        handle.close()
    neatload_io.remove_leftovers()  # what atexit runs
    assert not result.work_dir.exists()


@pytest.mark.parametrize(
    "data",
    [b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "id,name\n1,a\n".encode("utf-16")],
)
def test_binary_or_utf16_file_exits_3(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(UnreadableInputError, match="binary") as exc:
        prepass(_write(tmp_path, data))
    assert exc.value.exit_code == 3


def test_malformed_count_is_separate() -> None:
    with prepass(DATA_DIR / "ragged_rows.csv") as result:
        assert (result.ragged_count, result.malformed_count) == (2, 0)
