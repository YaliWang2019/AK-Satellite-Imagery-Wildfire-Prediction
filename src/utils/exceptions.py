"""
Custom Exception Classes.

This module defines custom exception classes for the Alaska Wildfire
Prediction project to provide more specific error handling.
"""


class WildfirePredictionError(Exception):
    """Base exception for all project errors."""
    pass


class DataLoadError(WildfirePredictionError):
    """Error loading satellite or weather data."""
    pass


class DataValidationError(WildfirePredictionError):
    """Error validating input data."""
    pass


class CRSError(WildfirePredictionError):
    """Error related to coordinate reference systems."""
    pass


class PreprocessingError(WildfirePredictionError):
    """Error during data preprocessing."""
    pass


class ModelError(WildfirePredictionError):
    """Error related to model training or inference."""
    pass


class ConfigurationError(WildfirePredictionError):
    """Error related to project configuration."""
    pass


class APICredentialsError(WildfirePredictionError):
    """Error with API credentials or authentication."""
    pass


class InsufficientDataError(WildfirePredictionError):
    """Error when there's not enough data for processing."""
    pass


class GeoProcessingError(WildfirePredictionError):
    """Error during geospatial operations."""
    pass


class ValidationError(WildfirePredictionError):
    """Error during validation checks."""
    pass


def handle_exception(
    error: Exception,
    context: str = "",
    reraise: bool = True,
) -> None:
    """
    Handle an exception with context information.
    
    Args:
        error: The exception that was raised
        context: Additional context about where the error occurred
        reraise: Whether to re-raise the exception after handling
    
    Example:
        >>> try:
        ...     load_data()
        ... except Exception as e:
        ...     handle_exception(e, "loading satellite data")
    """
    error_type = type(e).__name__
    message = f"Error: {error_type}"
    
    if context:
        message = f"{context} | {message}"
    
    if str(error):
        message = f"{message} | Details: {str(error)}"
    
    # Log or print the error
    print(f"ERROR: {message}")
    
    if reraise:
        raise
