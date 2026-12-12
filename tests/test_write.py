"""Tests for neatload.write: overwrite rules and atomic outputs."""

from pathlib import Path

import polars as pl
import pytest

from neatload.errors import ConfigError
from neatload.write import TEMP_SUFFIX, AtomicOutputs, check_outputs


def test_check_outputs_refuses_existing_files(tmp_path: Path) -> None:
    existing = tmp_path / "out.parquet"
    existing.write_bytes(b"old")
    with pytest.raises(ConfigError, match="--overwrite") as exc:
        check_outputs([existing, tmp_path / "out.sql"], overwrite=False)
    assert exc.value.exit_code == 2
    assert "out.parquet" in str(exc.value) and "out.sql" not in str(exc.value)


def test_check_outputs_allows_overwrite_and_new_files(tmp_path: Path) -> None:
    existing = tmp_path / "out.parquet"
    existing.write_bytes(b"old")
    check_outputs([existing], overwrite=True)
    check_outputs([tmp_path / "new.parquet"], overwrite=False)


def test_temp_files_sit_next_to_the_final_name(tmp_path: Path) -> None:
    with AtomicOutputs() as out:
        temp = out.temp_for(tmp_path / "out.sql")
        assert temp.parent == tmp_path
        assert temp.name.startswith(".out.sql.") and temp.name.endswith(TEMP_SUFFIX)


def test_commit_renames_into_place(tmp_path: Path) -> None:
    final = tmp_path / "out.sql"
    final.write_text("old", encoding="utf-8")
    with AtomicOutputs() as out:
        out.write_text(final, "CREATE TABLE t ();\n")
        assert final.read_text(encoding="utf-8") == "old"  # not until commit
        out.commit()
    assert final.read_text(encoding="utf-8") == "CREATE TABLE t ();\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.sql"]


def test_no_commit_leaves_nothing_behind(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), AtomicOutputs() as out:
        out.write_text(tmp_path / "out.sql", "partial")
        raise RuntimeError("crash mid-run")
    assert list(tmp_path.iterdir()) == []


def test_discard_drops_one_output(tmp_path: Path) -> None:
    with AtomicOutputs() as out:
        out.write_text(tmp_path / "a.sql", "a")
        out.write_text(tmp_path / "rejects.csv", "header only")
        out.discard(tmp_path / "rejects.csv")
        out.commit()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.sql"]


def test_creates_missing_output_folder(tmp_path: Path) -> None:
    final = tmp_path / "new" / "dir" / "out.sql"
    with AtomicOutputs() as out:
        out.write_text(final, "x")
        out.commit()
    assert final.read_text(encoding="utf-8") == "x"


def test_sink_batches_writes_fixed_row_groups(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    from neatload.write import PARQUET_ROW_GROUP_SIZE, sink_batches

    path = tmp_path / "out.parquet"
    total = 2 * PARQUET_ROW_GROUP_SIZE + 5
    batches = (  # frames that don't line up with row groups
        pl.DataFrame({"n": range(start, min(start + 50_000, total))})
        for start in range(0, total, 50_000)
    )
    sink_batches(batches, pl.Schema({"n": pl.Int64}), path)
    meta = pq.ParquetFile(path).metadata
    sizes = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
    assert sizes == [PARQUET_ROW_GROUP_SIZE, PARQUET_ROW_GROUP_SIZE, 5]
    assert meta.row_group(0).column(0).compression == "ZSTD"
    assert pl.read_parquet(path)["n"].to_list() == list(range(total))


def test_sink_batches_with_no_rows_writes_an_empty_file(tmp_path: Path) -> None:
    from neatload.write import sink_batches

    path = tmp_path / "out.parquet"
    schema = pl.Schema({"a": pl.String, "d": pl.Date})
    sink_batches(iter([]), schema, path)
    df = pl.read_parquet(path)
    assert df.height == 0 and df.schema == schema
