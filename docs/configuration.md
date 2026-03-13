# Configuration Guide

This document explains all configuration options for the Alaska Wildfire Prediction project.

## Table of Contents
- [Environment Variables](#environment-variables)
- [Coordinate Reference Systems](#coordinate-reference-systems)
- [Data Directories](#data-directories)
- [API Credentials](#api-credentials)
- [Model Configuration](#model-configuration)
- [Time Windows](#time-windows)

---

## Environment Variables

Create a `.env` file in the project root by copying `.env.example`:

```bash
cp .env.example .env
```

### Required Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `COPERNICUS_USERNAME` | Copernicus Data Space email | `your@email.com` |
| `COPERNICUS_PASSWORD` | Copernicus Data Space password | `your_password` |

### Optional Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DATA_DIR` | Base data directory | `./data` |
| `PROCESSED_DATA_DIR` | Processed data directory | `./data/processed` |
| `MODELS_DIR` | Saved models directory | `./models` |
| `LOG_DIR` | Log files directory | `./logs` |
| `LOG_LEVEL` | Logging verbosity | `INFO` (10=DEBUG, 20=INFO, 30=WARNING, 40=ERROR) |
| `ECMWF_API_KEY` | ECMWF API key | - |
| `ECMWF_API_URL` | ECMWF API URL | `https://api.ecmwf.int/v1` |

---

## Coordinate Reference Systems

### Default CRS

The project uses **Alaska Albers (EPSG:3338)** as the default coordinate reference system for Alaska data.

```python
# Define default CRS
DEFAULT_CRS = "EPSG:3338"
```

### Common CRS Codes

| CRS Code | Name | Use Case |
|----------|------|----------|
| `EPSG:3338` | Alaska Albers | Statewide analysis |
| `EPSG:32604` | UTM Zone 4N | Interior Alaska |
| `EPSG:32605` | UTM Zone 5N | South-central Alaska |
| `EPSG:4326` | WGS84 | Latitude/Longitude (GPS) |

### CRS Conversion

```python
from pyproj import CRS, Transformer

# Define source and target CRS
source_crs = CRS.from_epsg(4326)  # WGS84
target_crs = CRS.from_epsg(3338)  # Alaska Albers

# Create transformer
transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)

# Transform coordinates
x, y = transformer.transform(-151.5, 64.5)  # lon, lat -> x, y
```

---

## Data Directories

The project expects the following directory structure:

```
AK-Satellite-Imagery-Wildfire-Prediction/
├── data/
│   ├── raw/                    # Original satellite/weather data
│   │   ├── sentinel-1/        # SAR data
│   │   ├── sentinel-2/        # Optical imagery
│   │   ├── landsat/           # Landsat data
│   │   └── weather/           # ERA5/weather data
│   ├── processed/             # Preprocessed data
│   │   ├── clipped/          # GeoTIFFs clipped to AOI
│   │   ├── resampled/        # Resampled to common resolution
│   │   └── merged/           # Multi-source merged datasets
│   └── features/              # Extracted ML features
├── models/                     # Trained model checkpoints
├── logs/                       # Log files
└── notebooks/                  # Jupyter notebooks
```

### Customizing Paths

```python
import os
from pathlib import Path

# Set custom data directory
os.environ["DATA_DIR"] = "/path/to/data"
os.environ["MODELS_DIR"] = "/path/to/models"
```

---

## API Credentials

### Copernicus Data Space (Sentinel Data)

1. Register at https://dataspace.copernicus.eu/
2. Set credentials in `.env`:
```
COPERNICUS_USERNAME=your_email@example.com
COPERNICUS_PASSWORD=your_password
```

### ECMWF (ERA5 Weather Data)

1. Register at https://www.ecmwf.int/
2. Get API key from your profile
3. Set in `.env`:
```
ECMWF_API_KEY=your_api_key
```

### Google Earth Engine (Optional)

1. Create a Google Cloud project
2. Enable Earth Engine API
3. Create service account and download JSON key
4. Set in `.env`:
```
GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account.json
```

---

## Model Configuration

### CNN-LSTM Model

```python
# Model hyperparameters
MODEL_CONFIG = {
    "image_size": 256,           # Input image dimensions
    "bands": 13,                 # Number of input bands
    "lstm_hidden": 128,          # LSTM hidden units
    "lstm_layers": 2,            # Number of LSTM layers
    "dropout": 0.3,              # Dropout rate
    "num_classes": 3,            # High/Moderate/No Risk
}
```

### Training Parameters

```python
TRAINING_CONFIG = {
    "batch_size": 32,
    "learning_rate": 1e-4,
    "epochs": 100,
    "optimizer": "adam",
    "scheduler": " ReduceLROnPlateau",
    "early_stopping_patience": 10,
}
```

---

## Time Windows

### Fire Risk Prediction Windows

The model predicts fire risk over different time horizons:

| Window | Description | Use Case |
|--------|-------------|----------|
| 1 month | Short-term prediction | Immediate resource allocation |
| 3 months | Seasonal prediction | Fire crew positioning |
| 6 months | Long-term prediction | Strategic planning |

### Data Time Ranges

```python
# Example time configurations
TIME_CONFIG = {
    # Historical data for model training
    "training_period": ("2010-01-01", "2022-12-31"),
    
    # Validation period
    "validation_period": ("2023-01-01", "2023-12-31"),
    
    # Prediction window (days before fire event)
    "prediction_window": 30,  # days
    
    # Historical lookback for features
    "lookback_window": 90,  # days
}
```

---

## Satellite Data Specifications

### Sentinel-2 Bands

| Band | Wavelength | Resolution | Description |
|------|------------|------------|-------------|
| B02 | 490 nm | 10m | Blue |
| B03 | 560 nm | 10m | Green |
| B04 | 665 nm | 10m | Red |
| B08 | 842 nm | 10m | NIR |
| B11 | 1610 nm | 20m | SWIR |
| B12 | 2190 nm | 20m | SWIR |

### Sentinel-1 Polarizations

| Polarization | Description |
|--------------|-------------|
| VV | Vertical-Vertical |
| VH | Vertical-Horizontal |
| HH | Horizontal-Horizontal |
| HV | Horizontal-Vertical |

---

## Weather Variables

### ERA5 Variables

| Variable | Unit | Description |
|----------|------|-------------|
| temperature_2m | K | 2m air temperature |
| relative_humidity | % | 2m relative humidity |
| wind_speed_10m | m/s | 10m wind speed |
| wind_direction_10m | degrees | 10m wind direction |
| precipitation | m | Total precipitation |
| surface_pressure | Pa | Surface pressure |

---

## Example Configuration File

Create a `.env` file:

```bash
# Data directories
DATA_DIR=./data
PROCESSED_DATA_DIR=./data/processed
MODELS_DIR=./models
LOG_DIR=./logs

# API credentials
COPERNICUS_USERNAME=your_email@example.com
COPERNICUS_PASSWORD=your_password
ECMWF_API_KEY=your_ecmwf_key

# Logging
LOG_LEVEL=INFO

# Model settings
MODEL_NAME=cnn_lstm
IMAGE_SIZE=256
```

---

## Loading Configuration

```python
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Access configuration
data_dir = os.getenv("DATA_DIR", "./data")
log_level = int(os.getenv("LOG_LEVEL", 20))
```

---

## Troubleshooting Configuration Issues

### Common Problems

1. **Missing credentials**: Ensure `.env` file exists with required variables
2. **Invalid CRS**: Verify all data is in the correct projection
3. **Wrong paths**: Check that data directories exist and are accessible

See [Troubleshooting Guide](troubleshooting.md) for more help.
