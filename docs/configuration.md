# Configuration Guide

This document describes all configuration options and environment variables used by the Alaska Wildfire Prediction project.

## Environment Setup

Copy `.env.example` to `.env` and fill in required values:

```bash
cp .env.example .env
```

## Configuration Variables

### Data & API Credentials

| Variable | Required | Example | Description |
|----------|----------|---------|-------------|
| `COPERNICUS_USERNAME` | Yes | `user@example.com` | Copernicus Data Space Ecosystem login |
| `COPERNICUS_PASSWORD` | Yes | `password123` | Copernicus password |
| `ECMWF_API_KEY` | Yes | `abc123def456` | ECMWF ERA5 Climate Reanalysis API key |
| `ECMWF_API_URL` | No | `https://cds.climate.copernicus.eu/api/v2` | ERA5 API endpoint (default shown) |
| `GOOGLE_APPLICATION_CREDENTIALS` | No | `credentials.json` | Path to Google Earth Engine service account (optional) |

### Paths & Directories

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_DIR` | `./data` | Root data directory |
| `RAW_DATA_DIR` | `./data/raw` | Original satellite and weather data |
| `PROCESSED_DATA_DIR` | `./data/processed` | Cleaned and preprocessed datasets |
| `MODELS_DIR` | `./models` | Trained model artifacts |
| `LOGS_DIR` | `./logs` | Application and training logs |

### Geospatial Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `DEFAULT_CRS` | `EPSG:3338` | Alaska Albers Equal Area projection (recommended for Alaska) |
| `SENTINEL_UTM_ZONE` | `6N` | UTM zone for Sentinel data (varies by region) |

**Note on CRS:** 
- **Alaska-specific analysis**: Use `EPSG:3338` (Alaska Albers Equal Area) for consistent distance/area measurements
- **Sentinel data**: Typically in UTM zones; automatically detected during preprocessing
- **Transform details**: See [preprocessing_pipeline.md](preprocessing_pipeline.md#coordinate-reference-systems) for CRS handling

### Data Processing Parameters

| Variable | Default | Description |
|----------|---------|-------------|
| `CHUNK_SIZE` | `1024` | Raster chunking size for memory-efficient processing (pixels) |
| `MAX_CLOUD_COVER` | `20` | Cloud cover threshold (%) for filtering satellite scenes |

### Model & Training

| Variable | Default | Description |
|----------|---------|-------------|
| `RANDOM_SEED` | `42` | Reproducibility seed for numpy, torch, and sklearn |
| `BATCH_SIZE` | `32` | Training batch size |

## Quick Setup Example

```bash
# 1. Create .env from template
cp .env.example .env

# 2. Edit .env with your credentials
export COPERNICUS_USERNAME=your_username
export COPERNICUS_PASSWORD=your_password
export ECMWF_API_KEY=your_api_key

# 3. Verify directories are created
mkdir -p ./data/raw ./data/processed ./models ./logs

# 4. Test configuration
python -c "import os; print(f'CRS: {os.getenv(\"DEFAULT_CRS\")}')"
```

## Loading Configuration in Code

### Option 1: Environment Variables (Recommended)

```python
import os
from dotenv import load_dotenv

load_dotenv()  # Load from .env

crs = os.getenv("DEFAULT_CRS", "EPSG:3338")
data_dir = os.getenv("DATA_DIR", "./data")
```

### Option 2: Config Module

```python
from src.config import settings

print(settings.DEFAULT_CRS)
print(settings.DATA_DIR)
print(settings.RANDOM_SEED)
```

## Time Windows & Thresholds

When analyzing fire risk, use these standard windows:

- **Short-term (1 month)**: 30 days of antecedent data + 30-day forecast window
- **Medium-term (3 months)**: 90 days of antecedent data + 30-day forecast window
- **Long-term (6 months)**: 180 days of antecedent data + 30-day forecast window

**Vegetation index thresholds** (NDVI):
- High vegetation: NDVI > 0.7
- Moderate vegetation: 0.4 < NDVI ≤ 0.7
- Low vegetation (fuel): NDVI ≤ 0.4

**Fire risk classification**:
- **High Risk**: Vegetation index < threshold AND weather indices above 75th percentile
- **Moderate Risk**: Mixed indicators
- **No Risk**: Dense vegetation (NDVI > 0.7) OR low weather stress

## Troubleshooting Configuration

### CRS Mismatch Errors
If you see `CRS mismatch` errors, verify:
1. `DEFAULT_CRS` is set to `EPSG:3338` for Alaska-focused work
2. Input data CRS is correctly detected (check rasterio metadata)
3. All transformations use the same target CRS

See [troubleshooting.md](troubleshooting.md#crs-mismatches) for debugging steps.

### API Authentication Failures
- Double-check credentials in `.env`
- Ensure `.env` is in project root (same folder as `README.md`)
- Verify API credentials are still valid (re-register if expired)

### Memory Issues
- Increase `CHUNK_SIZE` to reduce intermediate array sizes
- Reduce `BATCH_SIZE` for model training
- See [troubleshooting.md](troubleshooting.md#memory-errors) for full guide

## Related Documentation

- [Setup Guide](setup.md) — Environment and dependency setup
- [Data Sources](data_sources.md) — Available satellite and weather data
- [Preprocessing Pipeline](preprocessing_pipeline.md) — Data processing workflow
- [Logging Guide](logging.md) — How to enable debugging and logging
