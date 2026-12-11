"""Tests for neatload.write: overwrite rules and atomic outputs."""

from pathlib import Path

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
