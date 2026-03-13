"""
Logging Configuration Module.

This module provides standardized logging utilities for the Alaska
Wildfire Prediction project. It sets up consistent logging format
across all modules with different verbosity levels.
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Union


def setup_logger(
    name: str = "wildfire_prediction",
    level: int = logging.INFO,
    log_file: Optional[Union[str, Path]] = None,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """
    Set up a logger with consistent formatting.
    
    Args:
        name: Logger name
        level: Logging level (default: INFO)
        log_file: Optional path to log file
        format_string: Custom format string
    
    Returns:
        Configured logger instance
    
    Example:
        >>> logger = setup_logger("data_loader", logging.DEBUG)
        >>> logger.info("Loading satellite data...")
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid adding duplicate handlers
    if logger.handlers:
        return logger
    
    # Default format
    if format_string is None:
        format_string = (
            "%(asctime)s | %(levelname)-8s | %(name)s | "
            "%(filename)s:%(lineno)d | %(message)s"
        )
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get or create a logger for a module.
    
    This is a convenience function that creates a logger with
    the standard project configuration.
    
    Args:
        name: Logger name (typically __name__ of the module)
    
    Returns:
        Logger instance
    
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing data")
    """
    return setup_logger(name)


class LogContext:
    """
    Context manager for temporary logging level changes.
    
    Useful for changing verbosity within a specific block of code
    without affecting the global logging configuration.
    
    Example:
        >>> logger = get_logger(__name__)
        >>> with LogContext(logger, logging.DEBUG):
        ...     logger.debug("Detailed debug info")
    """
    
    def __init__(
        self,
        logger: logging.Logger,
        level: int,
    ):
        """
        Initialize log context.
        
        Args:
            logger: Logger to modify
            level: Temporary logging level
        """
        self.logger = logger
        self.level = level
        self.original_level = logger.level
    
    def __enter__(self):
        """Enter context - set new level."""
        self.logger.setLevel(self.level)
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context - restore original level."""
        self.logger.setLevel(self.original_level)


class StructuredLogger:
    """
    Enhanced logger with structured logging capabilities.
    
    Provides methods for logging with structured data that can
    be easily parsed by log aggregation systems.
    """
    
    def __init__(self, name: str, log_dir: Optional[Path] = None):
        """
        Initialize structured logger.
        
        Args:
            name: Logger name
            log_dir: Optional directory for log files
        """
        self.name = name
        
        # Set up log file path
        if log_dir is not None:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d")
            log_file = log_dir / f"{name}_{timestamp}.log"
        else:
            log_file = None
        
        self.logger = setup_logger(name, log_file=log_file)
    
    def log(
        self,
        level: int,
        message: str,
        **kwargs,
    ) -> None:
        """
        Log a message with structured data.
        
        Args:
            level: Logging level
            message: Log message
            **kwargs: Additional structured data to log
        """
        if kwargs:
            extra_info = " | ".join(f"{k}={v}" for k, v in kwargs.items())
            message = f"{message} | {extra_info}"
        
        self.logger.log(level, message)
    
    def info(self, message: str, **kwargs) -> None:
        """Log info level message."""
        self.log(logging.INFO, message, **kwargs)
    
    def debug(self, message: str, **kwargs) -> None:
        """Log debug level message."""
        self.log(logging.DEBUG, message, **kwargs)
    
    def warning(self, message: str, **kwargs) -> None:
        """Log warning level message."""
        self.log(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs) -> None:
        """Log error level message."""
        self.log(logging.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs) -> None:
        """Log critical level message."""
        self.log(logging.CRITICAL, message, **kwargs)


def log_function_call(
    logger: logging.Logger,
    *args,
    **kwargs,
):
    """
    Decorator to log function calls with arguments.
    
    Example:
        >>> @log_function_call
        ... def process_data(data):
        ...     return data
    """
    def decorator(func):
        def wrapper(*func_args, **func_kwargs):
            logger.debug(
                f"Calling {func.__name__} with "
                f"args={func_args}, kwargs={func_kwargs}"
            )
            try:
                result = func(*func_args, **func_kwargs)
                logger.debug(f"{func.__name__} completed successfully")
                return result
            except Exception as e:
                logger.error(f"{func.__name__} failed: {e}")
                raise
        return wrapper
    return decorator


# Default logger configuration
DEFAULT_LOG_LEVEL = int(os.getenv("LOG_LEVEL", logging.INFO))
LOG_DIR = Path(os.getenv("LOG_DIR", "./logs"))

# Create default logger
default_logger = setup_logger(
    "wildfire_prediction",
    level=DEFAULT_LOG_LEVEL,
    log_file=LOG_DIR / f"wildfire_{datetime.now().strftime('%Y%m%d')}.log"
)
