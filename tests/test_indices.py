"""
Unit tests for vegetation index calculations.

Tests verify formula correctness, numerical stability, and edge case handling
for NDVI, NBR, and NDWI functions.
"""

import pytest
import numpy as np
from src.features.indices import ndvi, nbr, ndwi


class TestNDVI:
    """Test suite for NDVI computation."""

    def test_ndvi_basic(self):
        """Test NDVI with simple known values."""
        red = np.array([[100, 150], [120, 110]], dtype=np.float32)
        nir = np.array([[500, 600], [520, 510]], dtype=np.float32)

        result = ndvi(red, nir)

        assert result.shape == red.shape
        # NDVI = (NIR - Red) / (NIR + Red)
        # (500 - 100) / (500 + 100) = 400 / 600 ≈ 0.667
        assert np.isclose(result[0, 0], 0.6666667, rtol=1e-5)

    def test_ndvi_identical_bands(self):
        """Test NDVI when red and NIR are identical (zero)."""
        red = np.array([[100, 150], [120, 110]], dtype=np.float32)
        nir = np.array([[100, 150], [120, 110]], dtype=np.float32)

        result = ndvi(red, nir)

        # (NIR - Red) / (NIR + Red) = 0 / (2 * value) = 0
        assert np.allclose(result, 0.0)

    def test_ndvi_zero_sum(self):
        """Test NDVI when sum is zero (red + nir = 0)."""
        red = np.array([[100, -100]], dtype=np.float32)
        nir = np.array([[-100, 100]], dtype=np.float32)

        result = ndvi(red, nir, safe_divide=True)

        # When red + nir = 0, result is -inf (div by zero) or inf
        assert np.isinf(result[0, 0])  # -200 / 0 = -inf
        assert np.isinf(result[0, 1])  # 200 / 0 = inf

    def test_ndvi_shape_mismatch(self):
        """Test NDVI raises error on shape mismatch."""
        red = np.array([[100, 150], [120, 110]], dtype=np.float32)
        nir = np.array([[500, 600]], dtype=np.float32)

        with pytest.raises(ValueError, match="shapes do not match"):
            ndvi(red, nir)

    def test_ndvi_preserves_dtype(self):
        """Test that NDVI output is float32."""
        red = np.array([[100, 150]], dtype=np.int32)
        nir = np.array([[500, 600]], dtype=np.int32)

        result = ndvi(red, nir)

        assert result.dtype == np.float32

    def test_ndvi_with_nan_input(self):
        """Test NDVI handling of NaN values."""
        red = np.array([[100, np.nan]], dtype=np.float32)
        nir = np.array([[500, 600]], dtype=np.float32)

        result = ndvi(red, nir)

        assert not np.isnan(result[0, 0])
        assert np.isnan(result[0, 1])


class TestNBR:
    """Test suite for NBR computation."""

    def test_nbr_basic(self):
        """Test NBR with simple known values."""
        nir = np.array([[500, 600], [520, 510]], dtype=np.float32)
        swir2 = np.array([[200, 250], [220, 210]], dtype=np.float32)

        result = nbr(nir, swir2)

        assert result.shape == nir.shape
        # NBR = (NIR - SWIR2) / (NIR + SWIR2)
        # (500 - 200) / (500 + 200) = 300 / 700 ≈ 0.4286
        assert np.isclose(result[0, 0], 300 / 700, rtol=1e-5)

    def test_nbr_identical_bands(self):
        """Test NBR when NIR and SWIR2 are identical."""
        nir = np.array([[500, 600]], dtype=np.float32)
        swir2 = np.array([[500, 600]], dtype=np.float32)

        result = nbr(nir, swir2)

        # (NIR - SWIR2) / (NIR + SWIR2) = 0 / (2 * value) = 0
        assert np.allclose(result, 0.0)

    def test_nbr_shape_mismatch(self):
        """Test NBR raises error on shape mismatch."""
        nir = np.array([[500, 600]], dtype=np.float32)
        swir2 = np.array([[200, 250], [220, 210]], dtype=np.float32)

        with pytest.raises(ValueError, match="shapes do not match"):
            nbr(nir, swir2)


class TestNDWI:
    """Test suite for NDWI computation."""

    def test_ndwi_basic(self):
        """Test NDWI with simple known values."""
        nir = np.array([[500, 600]], dtype=np.float32)
        swir1 = np.array([[300, 350]], dtype=np.float32)

        result = ndwi(nir, swir1)

        assert result.shape == nir.shape
        # NDWI = (NIR - SWIR1) / (NIR + SWIR1)
        # (500 - 300) / (500 + 300) = 200 / 800 = 0.25
        assert np.isclose(result[0, 0], 0.25, rtol=1e-5)

    def test_ndwi_identical_bands(self):
        """Test NDWI when NIR and SWIR1 are identical."""
        nir = np.array([[500, 600]], dtype=np.float32)
        swir1 = np.array([[500, 600]], dtype=np.float32)

        result = ndwi(nir, swir1)

        assert np.allclose(result, 0.0)

    def test_ndwi_shape_mismatch(self):
        """Test NDWI raises error on shape mismatch."""
        nir = np.array([[500, 600], [520, 510]], dtype=np.float32)
        swir1 = np.array([[300, 350]], dtype=np.float32)

        with pytest.raises(ValueError, match="shapes do not match"):
            ndwi(nir, swir1)


class TestIndicesEdgeCases:
    """Test edge cases across all indices."""

    def test_zero_arrays(self):
        """Test indices with zero-valued arrays."""
        zeros = np.zeros((10, 10), dtype=np.float32)
        ones = np.ones((10, 10), dtype=np.float32)

        # NDVI = (nir - red) / (nir + red) = (1 - 0) / (1 + 0) = 1
        result_ndvi = ndvi(zeros, ones)
        assert np.allclose(result_ndvi, 1.0)

        # NBR = (nir - swir2) / (nir + swir2) = (1 - 0) / (1 + 0) = 1
        result_nbr = nbr(ones, zeros)
        assert np.allclose(result_nbr, 1.0)

    def test_large_scale_performance(self):
        """Test indices on larger arrays."""
        # Simulate a small Sentinel-2 scene (256x256)
        red = np.random.rand(256, 256).astype(np.float32) * 1000
        nir = np.random.rand(256, 256).astype(np.float32) * 1000

        result = ndvi(red, nir)

        assert result.shape == (256, 256)
        assert -1.0 <= np.nanmin(result) <= 1.0
        assert -1.0 <= np.nanmax(result) <= 1.0

    def test_safe_divide_consistency(self):
        """Test safe_divide parameter behavior."""
        red = np.array([[0, 100]], dtype=np.float32)
        nir = np.array([[0, 500]], dtype=np.float32)

        result_safe = ndvi(red, nir, safe_divide=True)
        result_unsafe = ndvi(red, nir, safe_divide=False)

        # Safe divide should suppress warnings and return NaN at problematic points
        assert np.isnan(result_safe[0, 0])
        # Both should be finite at non-zero points
        assert np.isfinite(result_safe[0, 1])
        assert np.isfinite(result_unsafe[0, 1])
