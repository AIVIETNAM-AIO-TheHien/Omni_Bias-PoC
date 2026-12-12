"""Shared pytest fixtures compatible with both Linux CI and Windows Store Python."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def work_dir() -> Iterator[Path]:
    """Isolated temporary directory without scanning shared OS pytest-of-<user> folders."""
    with tempfile.TemporaryDirectory(prefix="omni_poc_test_") as tmp:
        yield Path(tmp)
