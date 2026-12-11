"""Guards the fixtures themselves: committed files must match the generator."""

from pathlib import Path

import pytest

from tests.fixtures.expected import EXPECTED
from tests.fixtures.make_fixtures import DATA_DIR, check, generate


def test_committed_fixtures_match_expected() -> None:
    check(DATA_DIR)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_committed_fixture_is_up_to_date(name: str, tmp_path: Path) -> None:
    generate(tmp_path)
    assert (DATA_DIR / name).read_bytes() == (tmp_path / name).read_bytes(), (
        f"{name} is stale: run `uv run python tests/fixtures/make_fixtures.py` and commit"
    )
