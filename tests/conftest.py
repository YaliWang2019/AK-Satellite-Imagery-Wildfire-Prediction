"""
Pytest configuration and shared fixtures for test suite.
"""

import pytest
import numpy as np


@pytest.fixture
def sample_sentinel2_bands():
    """
    Fixture providing synthetic Sentinel-2 like bands.

    Returns a dictionary with realistic reflectance values (0-10000 scale).
    """
    np.random.seed(42)
    height, width = 128, 128

    return {
        "red": np.random.randint(0, 5000, size=(height, width), dtype=np.uint16),
        "nir": np.random.randint(5000, 10000, size=(height, width), dtype=np.uint16),
        "swir1": np.random.randint(3000, 7000, size=(height, width), dtype=np.uint16),
        "swir2": np.random.randint(2000, 6000, size=(height, width), dtype=np.uint16),
    }


@pytest.fixture
def zero_array():
    """Fixture providing a zero array."""
    return np.zeros((64, 64), dtype=np.float32)


@pytest.fixture
def ones_array():
    """Fixture providing an array of ones."""
    return np.ones((64, 64), dtype=np.float32)
