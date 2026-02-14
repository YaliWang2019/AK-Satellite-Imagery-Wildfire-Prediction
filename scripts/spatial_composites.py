"""
Spatial Composites Script for Sentinel-2 Imagery

This script generates cloud-free mosaics or monthly composites to reduce noise.
Uses xarray/dask for handling large datasets and compositing across time.
"""

import os
import glob
import numpy as np
import rioxarray as rxr
import xarray as xr
import dask.array as da
from dask.diagnostics import ProgressBar
import pandas as pd
from datetime import datetime
from rasterio.crs import CRS
from rasterio.transform import from_bounds

def load_ndvi_files(ndvi_dir="data/processed"):
    """
    Load all NDVI GeoTIFF files and organize by date.

    Args:
        ndvi_dir (str): Directory containing NDVI files

    Returns:
        dict: Dictionary of NDVI DataArrays keyed by date
    """
    ndvi_files = glob.glob(os.path.join(ndvi_dir, "*_NDVI.tif"))

    ndvi_data = {}
    for file_path in ndvi_files:
        filename = os.path.basename(file_path)
        # Extract date from filename (assuming format: S2B_MSIL2A_YYYYMMDD_..._NDVI.tif)
        date_str = filename.split('_')[2][:8]  # YYYYMMDD
        date = pd.to_datetime(date_str, format='%Y%m%d')

        ndvi = rxr.open_rasterio(file_path, chunks=True)  # Use chunks for dask
        ndvi_data[date] = ndvi

    return ndvi_data

def create_monthly_composite(ndvi_data, year, month, method='median'):
    """
    Create a monthly composite from NDVI data.

    Args:
        ndvi_data (dict): Dictionary of NDVI DataArrays by date
        year (int): Year for composite
        month (int): Month for composite
        method (str): Compositing method ('median', 'mean', 'max')

    Returns:
        xarray.DataArray: Monthly composite
    """
    # Filter data for the specified month
    monthly_data = []
    for date, ndvi in ndvi_data.items():
        if date.year == year and date.month == month:
            monthly_data.append(ndvi)

    if not monthly_data:
        print(f"No data found for {year}-{month:02d}")
        return None

    # Stack data along time dimension
    stacked = xr.concat(monthly_data, dim='time')

    # Apply compositing method
    if method == 'median':
        composite = stacked.median(dim='time', skipna=True)
    elif method == 'mean':
        composite = stacked.mean(dim='time', skipna=True)
    elif method == 'max':
        composite = stacked.max(dim='time', skipna=True)
    else:
        raise ValueError(f"Unsupported compositing method: {method}")

    return composite

def create_cloud_free_mosaic(ndvi_data, output_path, method='best_available'):
    """
    Create a cloud-free mosaic from multiple NDVI scenes.

    Args:
        ndvi_data (dict): Dictionary of NDVI DataArrays by date
        output_path (str): Output path for mosaic
        method (str): Mosaic method ('best_available', 'median')
    """
    if not ndvi_data:
        print("No NDVI data found for mosaicking")
        return

    if method == 'best_available':
        # Simple approach: use the most recent clear scene
        # In practice, you'd want more sophisticated cloud-free compositing
        sorted_dates = sorted(ndvi_data.keys(), reverse=True)
        mosaic = ndvi_data[sorted_dates[0]]  # Use most recent

    elif method == 'median':
        # Median composite across all dates
        data_arrays = list(ndvi_data.values())
        stacked = xr.concat(data_arrays, dim='time')
        mosaic = stacked.median(dim='time', skipna=True)

    else:
        raise ValueError(f"Unsupported mosaic method: {method}")

    # Save mosaic
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mosaic.rio.to_raster(output_path, driver='GTiff', dtype='float32')
    print(f"Saved mosaic: {output_path}")

def generate_monthly_composites(ndvi_data, output_dir="data/composites", method='median'):
    """
    Generate monthly composites for all available months.

    Args:
        ndvi_data (dict): Dictionary of NDVI DataArrays by date
        output_dir (str): Output directory
        method (str): Compositing method
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get unique year-month combinations
    dates = list(ndvi_data.keys())
    year_months = set((date.year, date.month) for date in dates)

    for year, month in sorted(year_months):
        composite = create_monthly_composite(ndvi_data, year, month, method)

        if composite is not None:
            output_path = os.path.join(output_dir, f"NDVI_{year}{month:02d}_composite.tif")
            composite.rio.to_raster(output_path, driver='GTiff', dtype='float32')
            print(f"Saved monthly composite: {output_path}")

def process_large_datasets_with_dask(ndvi_data, output_dir="data/composites"):
    """
    Process large datasets using Dask for memory efficiency.

    Args:
        ndvi_data (dict): Dictionary of NDVI DataArrays by date
        output_dir (str): Output directory
    """
    print("Processing with Dask...")

    with ProgressBar():
        # Example: Calculate temporal statistics
        data_arrays = list(ndvi_data.values())
        stacked = xr.concat(data_arrays, dim='time')

        # Compute mean NDVI over time
        mean_ndvi = stacked.mean(dim='time', skipna=True)

        # Compute NDVI anomaly (deviation from mean)
        anomaly = stacked - mean_ndvi

        # Save results
        mean_path = os.path.join(output_dir, "NDVI_temporal_mean.tif")
        mean_ndvi.rio.to_raster(mean_path, driver='GTiff', dtype='float32')
        print(f"Saved temporal mean: {mean_path}")

        # Save anomaly for a specific date (example)
        if len(data_arrays) > 0:
            anomaly_path = os.path.join(output_dir, "NDVI_anomaly_example.tif")
            anomaly.isel(time=0).rio.to_raster(anomaly_path, driver='GTiff', dtype='float32')
            print(f"Saved anomaly example: {anomaly_path}")

def create_dummy_composite_data(output_path):
    """
    Create dummy composite data for prototype when no real data exists.
    Creates 5-band composite: B04 (Red), B03 (Green), B02 (Blue), NDVI, NBR

    Args:
        output_path (str): Output path for dummy composite
    """
    print("Creating dummy composite data for prototype...")

    # Create dummy 1000x1000 5-band composite (B04, B03, B02, NDVI, NBR)
    height, width = 1000, 1000
    bands = 5  # B04, B03, B02, NDVI, NBR

    # Generate synthetic satellite data (0-3000 range for reflectance bands)
    np.random.seed(42)

    # RGB bands (B04, B03, B02) - realistic reflectance values
    red = np.random.rand(height, width).astype(np.float32) * 2000 + 500    # 500-2500
    green = np.random.rand(height, width).astype(np.float32) * 1800 + 400  # 400-2200
    blue = np.random.rand(height, width).astype(np.float32) * 1500 + 300   # 300-1800

    # NDVI (-1 to 1 range, realistic vegetation values)
    ndvi = np.random.rand(height, width).astype(np.float32) * 0.8 - 0.2  # -0.2 to 0.6

    # NBR (similar to NDVI, -1 to 1 range)
    nbr = np.random.rand(height, width).astype(np.float32) * 0.6 - 0.1   # -0.1 to 0.5

    # Stack bands: B04, B03, B02, NDVI, NBR
    composite_data = np.stack([red, green, blue, ndvi, nbr], axis=0)

    # Create coordinate system (dummy Alaska region)
    min_lon, min_lat, max_lon, max_lat = -149.5, 64.5, -146.5, 66.0
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    crs = CRS.from_epsg(4326)  # WGS84

    # Create xarray DataArray
    da = xr.DataArray(
        composite_data,
        dims=['band', 'y', 'x'],
        coords={
            'band': ['B04', 'B03', 'B02', 'NDVI', 'NBR'],
            'y': np.linspace(max_lat, min_lat, height),
            'x': np.linspace(min_lon, max_lon, width)
        }
    )

    # Set spatial attributes
    da.rio.write_crs(crs, inplace=True)
    da.rio.write_transform(transform, inplace=True)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    da.rio.to_raster(output_path, driver='GTiff', dtype='float32')
    print(f"Saved dummy 5-band composite: {output_path}")

if __name__ == "__main__":
    # Load NDVI data
    ndvi_data = load_ndvi_files()

    if not ndvi_data:
        print("No NDVI files found. Creating dummy composite data for prototype.")
        # Create dummy composite for CNN training
        create_dummy_composite_data("data/composites/S2_RGB_NDVI_NBR.tif")
        print("Dummy composite created for CNN training prototype.")
    else:
        print(f"Loaded {len(ndvi_data)} NDVI scenes")

        # Create cloud-free mosaic
        create_cloud_free_mosaic(ndvi_data, "data/composites/NDVI_mosaic.tif", method='median')

        # Generate monthly composites
        generate_monthly_composites(ndvi_data)

        # Process with Dask for large datasets
        process_large_datasets_with_dask(ndvi_data)
