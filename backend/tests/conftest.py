"""Shared test fixtures.

A single TestClient context avoids the asyncpg "another operation in
progress" error that occurs when multiple TestClient instances each
spin up their own event loop portal against the same connection pool.
"""

import os

import pytest
from fastapi.testclient import TestClient

# Keep integration tests deterministic by forcing local providers.
os.environ["EXTRACTION_PROVIDER"] = "mock"
os.environ["EMBEDDING_PROVIDER"] = "mock"

from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c
