"""
Utility functions for geospatial operations and CRS handling.

Provides validation and conversion utilities for coordinate reference systems
and geospatial bounds, with Alaska-specific defaults.
"""

from typing import Optional, Tuple
from src.core.errors import CRSError
import os


def get_epsg_code(crs_string: str) -> int:
    """
    Extract EPSG code from a CRS string.

    Args:
        crs_string: CRS string like "EPSG:3338" or "EPSG:4326"

    Returns:
        EPSG code as integer

    Raises:
        CRSError: If CRS string does not match expected format

    Example:
        >>> get_epsg_code("EPSG:3338")
        3338
    """
    if not isinstance(crs_string, str):
        raise CRSError(f"CRS must be string, got {type(crs_string)}")

    if crs_string.startswith("EPSG:"):
        try:
            return int(crs_string.split(":")[1])
        except (ValueError, IndexError):
            raise CRSError(f"Invalid EPSG format: {crs_string}")
    else:
        raise CRSError(f"Only EPSG: format supported, got {crs_string}")


def validate_crs(crs_string: str) -> bool:
    """
    Validate that a CRS string is properly formatted.

    Args:
        crs_string: CRS string to validate

    Returns:
        True if valid, raises CRSError otherwise

    Raises:
        CRSError: If CRS is invalid
    """
    try:
        get_epsg_code(crs_string)
        return True
    except CRSError:
        raise


def get_default_crs() -> str:
    """
    Get the default CRS for the project (Alaska Albers).

    Returns:
        CRS string (e.g., "EPSG:3338")

    Note:
        Alaska Albers Equal Area (EPSG:3338) is recommended for
        consistent distance/area measurements in Alaska-focused analysis.
    """
    return os.getenv("DEFAULT_CRS", "EPSG:3338")


def transform_bounds(
    bounds: Tuple[float, float, float, float],
    src_crs: str,
    dst_crs: str
) -> Tuple[float, float, float, float]:
    """
    Transform bounding box from one CRS to another.

    NOTE: This is a placeholder. Full implementation requires rasterio/pyproj.

    Args:
        bounds: (minx, miny, maxx, maxy) in source CRS
        src_crs: Source CRS (e.g., "EPSG:4326")
        dst_crs: Destination CRS (e.g., "EPSG:3338")

    Returns:
        Transformed bounds tuple

    Raises:
        CRSError: If CRS is invalid

    Example:
        >>> transform_bounds((0, 0, 10, 10), "EPSG:4326", "EPSG:3338")
        (transformed bounds)
    """
    validate_crs(src_crs)
    validate_crs(dst_crs)

    # TODO: Implement with pyproj or rasterio when available
    raise NotImplementedError(
        "CRS transformation requires rasterio/pyproj. "
        "Install via: conda install -c conda-forge rasterio pyproj"
    )
