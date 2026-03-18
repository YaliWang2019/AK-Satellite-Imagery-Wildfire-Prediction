# Logging & Error Handling Guide

This guide explains how to use logging and error handling in the Alaska Wildfire Prediction codebase.

## Overview

The project uses Python's standard `logging` module with a centralized configuration that outputs to both console and file. All project-specific errors inherit from `WildfireError` and provide structured context for debugging.

## Quick Start

### Enable Logging in Your Module

```python
from src.config.logging import setup_logger

logger = setup_logger(__name__)

logger.info("Starting data load")
logger.debug("Array shape: %s", array.shape)
logger.warning("Cloud cover > 20%")
logger.error("CRS mismatch detected", exc_info=True)
```

### Raise Project Errors

```python
from src.core.errors import DataValidationError, CRSError

# Example: Validate array shape
if array.shape != (256, 256):
    raise DataValidationError(f"Expected (256, 256), got {array.shape}")

# Example: Validate CRS
from src.utils import validate_crs
try:
    validate_crs(crs_string)
except CRSError as e:
    logger.error(f"Invalid CRS: {e}")
```

## Logging Levels

Use appropriate logging levels to help future contributors debug issues:

| Level | When to Use | Example |
|-------|------------|---------|
| `DEBUG` | Detailed diagnostic information (array values, loop iterations) | `logger.debug("Band NIR shape: %s", nir.shape)` |
| `INFO` | General informational messages (start/end of major steps) | `logger.info("Loaded Sentinel-2 scene")` |
| `WARNING` | Something unexpected but handled (low data quality, skipped scenes) | `logger.warning("Cloud cover 45% > threshold")` |
| `ERROR` | User-facing error that prevents operation | `logger.error("File not found: %s", filepath)` |
| `CRITICAL` | System unable to continue | `logger.critical("Out of memory during preprocessing")` |

## Error Handling Pattern

Always combine logging with structured error handling:

```python
from src.config.logging import setup_logger
from src.core.errors import DataLoadError, DataValidationError

logger = setup_logger(__name__)

def load_and_validate_image(filepath):
    """Load image and validate shape."""
    try:
        logger.info(f"Loading image: {filepath}")
        image = np.load(filepath)
        
        logger.debug(f"Image shape: {image.shape}")
        
        if image.shape != (256, 256):
            raise DataValidationError(
                f"Expected (256, 256), got {image.shape}"
            )
        
        logger.info("Image loaded and validated successfully")
        return image
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {filepath}")
        raise DataLoadError(f"Cannot load {filepath}: {e}") from e
        
    except DataValidationError as e:
        logger.error(f"Validation failed: {e}")
        raise
```

## Custom Exception Classes

All project errors should inherit from `WildfireError`:

```python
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
```

| Exception | When to Raise | Example |
|-----------|---------------|---------|
| `DataLoadError` | File I/O, parsing, API failures | File not found, corrupt GeoTIFF |
| `DataValidationError` | Shape, dtype, bounds checks fail | Shape (256, 256) != (512, 512) |
| `CRSError` | CRS mismatch, invalid EPSG code | CRS does not match expected projection |
| `PreprocessingError` | Cloud masking, band selection failure | No valid data after cloud removal |
| `ConfigurationError` | Environment variable or config missing | Missing COPERNICUS_USERNAME |
| `APIError` | External API call failed | Copernicus/ERA5 request timeout |
| `ModelError` | Model training, inference, evaluation | NaN in loss function |

## Logging Configuration

### Default Configuration

By default, logs are written to `./logs/wildfire.log` and output to console:

```
[2026-03-18 10:30:45] [wildfire] [INFO] Starting data load
[2026-03-18 10:30:46] [wildfire] [ERROR] File not found: sentinel2_20260101.tif
```

### Environment Variables

Control logging behavior via `.env`:

```bash
# Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
LOG_LEVEL=INFO

# Log directory
LOGS_DIR=./logs
```

### Custom Logger Setup

For module-specific loggers:

```python
from src.config.logging import setup_logger

# Console + file logging
logger = setup_logger(
    name="my_module",
    level=logging.DEBUG,
    log_file="./logs/my_module.log",
    format_style="standard"
)

# JSON logging (for structured output to log aggregation systems)
logger = setup_logger(
    name="my_module",
    format_style="json"
)
```

## Best Practices

### DO ✓

- Log at the start and end of major operations
- Include context (file paths, array shapes, CRS values)
- Raise custom exceptions with clear error messages
- Use `exc_info=True` when logging exceptions

```python
logger.info(f"Processing scene: {scene_id}")

try:
    result = process_scene(scene)
    logger.info("Scene processed successfully")
except Exception as e:
    logger.error(f"Failed to process scene {scene_id}", exc_info=True)
    raise PreprocessingError(f"Scene {scene_id} failed: {e}") from e
```

### DON'T ✗

- Print to console instead of logging
- Log sensitive information (API keys, credentials)
- Catch all exceptions without re-raising or handling
- Ignore exception context

```python
# BAD
print("Processing scene")  # Use logger instead
except Exception:
    pass  # Silent failure

# GOOD
logger.info("Processing scene")
except Exception as e:
    logger.error("Failed to process", exc_info=True)
    raise
```

## Debugging with Logs

### Enable Debug Logging

```bash
# Set LOG_LEVEL=DEBUG in .env
LOG_LEVEL=DEBUG

# Or at runtime
import logging
from src.config.logging import logger
logger.setLevel(logging.DEBUG)
```

### Find Error Context

```bash
# Search for errors in log file
grep ERROR ./logs/wildfire.log

# View last 50 lines
tail -50 ./logs/wildfire.log

# Search by timestamp
grep "2026-03-18 10:3" ./logs/wildfire.log
```

### Common Error Patterns

**CRS Mismatch:**
```
[2026-03-18 10:30:47] [wildfire] [ERROR] CRS mismatch detected
CRSError: EPSG:3338 does not match EPSG:4326
```
→ Check [configuration.md](configuration.md#coordinate-reference-systems)

**Memory Error:**
```
[2026-03-18 10:31:00] [wildfire] [ERROR] Out of memory during preprocessing
```
→ Increase `CHUNK_SIZE` in [configuration.md](configuration.md#data-processing-parameters)

**Missing File:**
```
[2026-03-18 10:30:50] [wildfire] [ERROR] File not found: ./data/raw/scene_20260101.tif
```
→ Verify file path and ensure `RAW_DATA_DIR` is set correctly

## Related Documentation

- [Configuration Guide](configuration.md) — Environment variables and settings
- [Setup Guide](setup.md) — Development environment setup
- [Troubleshooting Guide](troubleshooting.md) — Common issues and solutions
