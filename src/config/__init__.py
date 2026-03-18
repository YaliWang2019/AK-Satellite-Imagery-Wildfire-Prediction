"""
Configuration and settings for Alaska Wildfire Prediction project.

Includes centralized logging setup and environment variable management.
"""

from src.config.logging import setup_logger, logger

__all__ = ["setup_logger", "logger"]
