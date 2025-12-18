# Setup & Environment Guide

This guide will help you set up the development environment for the Alaska Wildfire Prediction project.

## Prerequisites

- **Python**: 3.8 or higher (recommended: 3.9+)
- **Git**: For version control
- **Conda** or **venv**: For environment management (Conda recommended)

## System Dependencies

### Windows
```bash
# Install GDAL via conda (recommended)
conda install -c conda-forge gdal

# Or via pip (requires Visual Studio Build Tools)
pip install GDAL
```

### Linux (Ubuntu/Debian)
```bash
sudo apt-get update
sudo apt-get install gdal-bin libgdal-dev python3-gdal
```

### macOS
```bash
# Using Homebrew
brew install gdal

# Or using conda
conda install -c conda-forge gdal
```

## Environment Setup

### Option 1: Conda (Recommended)
```bash
# Clone the repository
git clone https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction.git
cd AK-Satellite-Imagery-Wildfire-Prediction

# Create conda environment
conda create -n wildfire-prediction python=3.9
conda activate wildfire-prediction

# Install geospatial dependencies
conda install -c conda-forge gdal rasterio geopandas xarray netcdf4 cartopy

# Install other dependencies (when requirements.txt is available)
pip install -r requirements.txt
```

### Option 2: Virtual Environment
```bash
# Clone the repository
git clone https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction.git
cd AK-Satellite-Imagery-Wildfire-Prediction

# Create virtual environment
python -m venv venv

# Activate environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Core Dependencies

The project requires these key packages:

### Geospatial Processing
- `rasterio`: Reading/writing raster data
- `geopandas`: Vector data processing
- `xarray`: Multi-dimensional arrays for satellite data
- `pyproj`: Coordinate reference system transformations

### Machine Learning
- `torch` or `tensorflow`: Deep learning framework
- `scikit-learn`: Traditional ML algorithms
- `numpy`, `pandas`: Data manipulation

### Satellite Data Access
- `sentinelsat`: Sentinel data download
- `earthengine-api`: Google Earth Engine (optional)
- `requests`: API calls for weather data

### Visualization
- `matplotlib`, `seaborn`: Plotting
- `folium`: Interactive maps
- `cartopy`: Geospatial plotting

## Environment Variables

Create a `.env` file in the project root:

```bash
# Copy the example file
cp .env.example .env
```

Required environment variables:
```bash
# Copernicus Data Space Ecosystem credentials
COPERNICUS_USERNAME=your_username
COPERNICUS_PASSWORD=your_password

# ECMWF ERA5 API key (for weather data)
ECMWF_API_KEY=your_api_key

# Optional: Google Earth Engine (if using GEE)
GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account.json

# Data directories
DATA_DIR=./data
PROCESSED_DATA_DIR=./data/processed
MODELS_DIR=./models
```

## Verification

Test your setup:

```python
# Test geospatial libraries
import rasterio
import geopandas as gpd
import xarray as xr
print("✓ Geospatial libraries working")

# Test ML libraries
import numpy as np
import pandas as pd
import sklearn
print("✓ ML libraries working")

# Test coordinate systems
from pyproj import CRS
crs = CRS.from_epsg(4326)  # WGS84
print(f"✓ CRS working: {crs}")
```

## Common Issues

### GDAL Installation Problems
- **Windows**: Use conda instead of pip for GDAL
- **Linux**: Ensure `libgdal-dev` is installed before pip packages
- **macOS**: Use Homebrew or conda, avoid system Python

### Memory Issues
- Satellite imagery processing requires significant RAM (8GB+ recommended)
- Use chunking with xarray for large datasets
- Consider using Dask for parallel processing

### CRS Mismatches
- Always check coordinate reference systems when combining datasets
- Alaska data commonly uses EPSG:3338 (Alaska Albers)
- Sentinel data uses UTM zones (EPSG:326XX for northern hemisphere)

## Next Steps

1. Verify your environment works with the test script above
2. Check out the [Data Sources Documentation](data_sources.md)
3. Review the [Preprocessing Pipeline](preprocessing_pipeline.md)
4. Join the [Discussion Forum](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/discussions)

## Getting Help

- **Issues**: Open a GitHub issue for bugs or setup problems
- **Discussions**: Use GitHub Discussions for questions
- **Mentors**: Contact Yali Wang (ywang35@alaska.edu) or Arghya Kusum Das (akdas@alaska.edu)