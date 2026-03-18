"""
Centralized logging configuration for Alaska Wildfire Prediction project.

This module provides:
- A shared logger that outputs to console and file
- Structured logging format for consistency
- Easy integration with JSON logging for production environments
"""

import logging
import logging.handlers
import os
from pathlib import Path


def setup_logger(
    name: str = "wildfire",
    level: int = logging.INFO,
    log_file: str = None,
    format_style: str = "standard"
) -> logging.Logger:
    """
    Configure and return a logger instance.

    Args:
        name: Logger name (usually __name__ or module name)
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path to write logs; if None, only console output
        format_style: "standard" for human-readable, "json" for machine-parseable

    Returns:
        Configured logger instance

    Example:
        >>> from src.config.logging import setup_logger
        >>> logger = setup_logger(__name__)
        >>> logger.info("Starting Data Load")
        >>> logger.error("File not found", exc_info=True)
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers (idempotent)
    if logger.hasHandlers():
        return logger

    logger.setLevel(level)

    # Format definitions
    if format_style == "json":
        formatter = logging.Formatter(
            '{"timestamp": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": "%(message)s"}',
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    else:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (if specified)
    if log_file:
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB per file
            backupCount=5
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# Default logger instance for project modules
logger = setup_logger(
    name="wildfire",
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    log_file=os.path.join(os.getenv("LOGS_DIR", "./logs"), "wildfire.log")
)
