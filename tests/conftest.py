from typing import Any

import mongomock
import pytest


def create_mock_db() -> Any:
    """Create an isolated mongomock database for tests."""
    client: Any = mongomock.MongoClient()
    return client["livo_intelligence"]


@pytest.fixture
def mock_db() -> Any:
    """Provide a fresh isolated mongomock database."""
    return create_mock_db()
