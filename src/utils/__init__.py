"""
Utility functions and classes.

This package provides common utilities including logging configuration,
custom exceptions, and helper functions.
"""

from .exceptions import (
    WildfirePredictionError,
    DataLoadError,
    DataValidationError,
    CRSError,
    PreprocessingError,
    ModelError,
    ConfigurationError,
    APICredentialsError,
    InsufficientDataError,
    GeoProcessingError,
)

from .logging_config import (
    setup_logger,
    get_logger,
    LogContext,
    StructuredLogger,
    log_function_call,
)

__all__ = [
    # Exceptions
    "WildfirePredictionError",
    "DataLoadError",
    "DataValidationError",
    "CRSError",
    "PreprocessingError",
    "ModelError",
    "ConfigurationError",
    "APICredentialsError",
    "InsufficientDataError",
    "GeoProcessingError",
    # Logging
    "setup_logger",
    "get_logger",
    "LogContext",
    "StructuredLogger",
    "log_function_call",
]
