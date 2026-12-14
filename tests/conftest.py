import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def db_url(tmp_path):
    """A fresh SQLite file URL for each test (forward slashes for SQLAlchemy)."""
    return f"sqlite:///{(tmp_path / 'meetings.db').as_posix()}"
