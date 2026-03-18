"""
Utility functions for path and directory management.

Provides consistent access to project data directories and ensures
directories exist before operations.
"""

import os
from pathlib import Path


def ensure_dir(path: str) -> Path:
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path (string or Path object)

    Returns:
        Path object pointing to the ensured directory

    Example:
        >>> data_dir = ensure_dir("./data/processed")
        >>> (data_dir / "results.nc").write_text("...")
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_data_dir() -> Path:
    """
    Get the project data directory (from DATA_DIR env var or default).

    Returns:
        Path object for data directory
    """
    return ensure_dir(os.getenv("DATA_DIR", "./data"))


def get_models_dir() -> Path:
    """
    Get the project models directory (from MODELS_DIR env var or default).

    Returns:
        Path object for models directory
    """
    return ensure_dir(os.getenv("MODELS_DIR", "./models"))


def get_logs_dir() -> Path:
    """
    Get the project logs directory (from LOGS_DIR env var or default).

    Returns:
        Path object for logs directory
    """
    return ensure_dir(os.getenv("LOGS_DIR", "./logs"))


def get_raw_data_dir() -> Path:
    """
    Get the raw data subdirectory.

    Returns:
        Path object for raw data directory
    """
    return ensure_dir(os.getenv("RAW_DATA_DIR", "./data/raw"))


def get_processed_data_dir() -> Path:
    """
    Get the processed data subdirectory.

    Returns:
        Path object for processed data directory
    """
    return ensure_dir(os.getenv("PROCESSED_DATA_DIR", "./data/processed"))
