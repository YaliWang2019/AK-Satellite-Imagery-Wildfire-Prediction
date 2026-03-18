"""
Custom exception classes for Alaska Wildfire Prediction project.

All project-specific errors inherit from `WildfireError` and provide
structured context for debugging and logging.
"""


class WildfireError(Exception):
    """Base exception for all wildfire prediction errors."""

    pass


class DataLoadError(WildfireError):
    """Raised when data cannot be loaded or parsed."""

    pass


class DataValidationError(WildfireError):
    """Raised when data fails validation (e.g., shape, dtype, bounds)."""

    pass


class CRSError(WildfireError):
    """Raised when coordinate reference system (CRS) operations fail."""

    pass


class PreprocessingError(WildfireError):
    """Raised during data preprocessing pipeline (cloud masking, band selection)."""

    pass


class ConfigurationError(WildfireError):
    """Raised when configuration is missing or invalid."""

    pass


class APIError(WildfireError):
    """Raised when external API call fails (Copernicus, ERA5, etc.)."""

    pass


class ModelError(WildfireError):
    """Raised during model training, inference, or evaluation."""

    pass
