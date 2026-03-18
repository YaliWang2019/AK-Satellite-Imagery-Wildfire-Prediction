"""
Core functionality for Alaska Wildfire Prediction project.

Includes error classes and foundational utilities.
"""

from src.core.errors import (
    WildfireError,
    DataLoadError,
    DataValidationError,
    CRSError,
    PreprocessingError,
    ConfigurationError,
    APIError,
    ModelError,
)

__all__ = [
    "WildfireError",
    "DataLoadError",
    "DataValidationError",
    "CRSError",
    "PreprocessingError",
    "ConfigurationError",
    "APIError",
    "ModelError",
]
