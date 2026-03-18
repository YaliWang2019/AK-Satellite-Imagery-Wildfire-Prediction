"""
Utility functions for data validation.

Provides shape, dtype, and CRS validation helpers for arrays and rasters.
"""

from typing import Optional, Tuple
import numpy as np
from src.core.errors import DataValidationError, CRSError
from src.utils.geospatial import validate_crs


def validate_array_shape(
    array: np.ndarray,
    expected_shape: Optional[Tuple[int, ...]] = None,
    min_dims: Optional[int] = None,
    max_dims: Optional[int] = None
) -> bool:
    """
    Validate array shape against constraints.

    Args:
        array: NumPy array to validate
        expected_shape: Expected shape tuple; if None, skipped
        min_dims: Minimum number of dimensions; if None, skipped
        max_dims: Maximum number of dimensions; if None, skipped

    Returns:
        True if all constraints pass

    Raises:
        DataValidationError: If shape does not match constraints

    Example:
        >>> arr = np.zeros((256, 256, 4))
        >>> validate_array_shape(arr, min_dims=2, max_dims=4)
        True
    """
    if not isinstance(array, np.ndarray):
        raise DataValidationError(f"Expected numpy array, got {type(array)}")

    if expected_shape is not None and array.shape != expected_shape:
        raise DataValidationError(
            f"Shape mismatch: expected {expected_shape}, got {array.shape}"
        )

    if min_dims is not None and len(array.shape) < min_dims:
        raise DataValidationError(
            f"Too few dimensions: expected at least {min_dims}, got {len(array.shape)}"
        )

    if max_dims is not None and len(array.shape) > max_dims:
        raise DataValidationError(
            f"Too many dimensions: expected at most {max_dims}, got {len(array.shape)}"
        )

    return True


def validate_array_dtype(
    array: np.ndarray,
    expected_dtype: Optional[np.dtype] = None,
    is_numeric: bool = False
) -> bool:
    """
    Validate array data type.

    Args:
        array: NumPy array to validate
        expected_dtype: Expected dtype; if None, skipped
        is_numeric: If True, require numeric dtype (int or float)

    Returns:
        True if dtype matches constraints

    Raises:
        DataValidationError: If dtype does not match constraints

    Example:
        >>> arr = np.zeros((10, 10), dtype=np.float32)
        >>> validate_array_dtype(arr, is_numeric=True)
        True
    """
    if not isinstance(array, np.ndarray):
        raise DataValidationError(f"Expected numpy array, got {type(array)}")

    if expected_dtype is not None and array.dtype != expected_dtype:
        raise DataValidationError(
            f"dtype mismatch: expected {expected_dtype}, got {array.dtype}"
        )

    if is_numeric and not np.issubdtype(array.dtype, np.number):
        raise DataValidationError(
            f"Expected numeric dtype, got {array.dtype}"
        )

    return True


def validate_crs_match(crs1: str, crs2: str) -> bool:
    """
    Validate that two CRS strings refer to the same coordinate system.

    Args:
        crs1: First CRS string (e.g., "EPSG:3338")
        crs2: Second CRS string (e.g., "EPSG:3338")

    Returns:
        True if CRS match

    Raises:
        CRSError: If CRS do not match or are invalid

    Example:
        >>> validate_crs_match("EPSG:3338", "EPSG:3338")
        True
    """
    try:
        validate_crs(crs1)
        validate_crs(crs2)
    except CRSError as e:
        raise CRSError(f"Invalid CRS in comparison: {e}")

    if crs1 != crs2:
        raise CRSError(
            f"CRS mismatch: {crs1} does not match {crs2}. "
            "Ensure all input datasets use the same projection."
        )

    return True
