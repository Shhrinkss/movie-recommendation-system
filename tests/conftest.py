import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_dataset  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def movies(dataset):
    return dataset[0]


@pytest.fixture(scope="session")
def ratings(dataset):
    return dataset[1]
