"""
Utility modules for Alaska Wildfire Prediction project.

Provides reusable functions for:
- Path and directory management
- Geospatial operations and CRS handling
- Data validation and shape checking
"""

from src.utils.paths import ensure_dir, get_data_dir, get_models_dir, get_logs_dir
from src.utils.geospatial import validate_crs, transform_bounds, get_epsg_code
from src.utils.validation import validate_array_shape, validate_array_dtype, validate_crs_match

__all__ = [
    # paths
    "ensure_dir",
    "get_data_dir",
    "get_models_dir",
    "get_logs_dir",
    # geospatial
    "validate_crs",
    "transform_bounds",
    "get_epsg_code",
    # validation
    "validate_array_shape",
    "validate_array_dtype",
    "validate_crs_match",
]
