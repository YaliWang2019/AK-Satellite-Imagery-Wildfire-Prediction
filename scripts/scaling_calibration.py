"""
Scaling and Calibration Script for Sentinel-2 Imagery

This script performs radiometric scaling and calibration of Sentinel-2 L2A
surface reflectance data to prepare for analysis.
"""

import os
import numpy as np
import rioxarray as rxr
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_bounds

def apply_scaling_factors(data, scaling_factor=0.0001):
    """
    Apply scaling factors to convert DN to reflectance.

    Args:
        data (xarray.DataArray): Digital Number data
        scaling_factor (float): Scaling factor for conversion

    Returns:
        xarray.DataArray: Scaled reflectance data
    """
    # Sentinel-2 L2A data is already in reflectance * 10000
    # Convert to 0-1 reflectance
    scaled_data = data * scaling_factor
    return scaled_data

def calibrate_sentinel2(data):
    """
    Apply Sentinel-2 specific calibration corrections.

    Args:
        data (xarray.DataArray): Scaled reflectance data

    Returns:
        xarray.DataArray: Calibrated data
    """
    # For L2A data, minimal calibration needed beyond scaling
    # Could add BRDF correction, adjacency effects, etc. here
    calibrated_data = data.copy()

    # Ensure values are within valid range
    calibrated_data = xr.where(calibrated_data > 1, 1, calibrated_data)
    calibrated_data = xr.where(calibrated_data < 0, 0, calibrated_data)

    return calibrated_data

def save_calibrated_data(data, output_path):
    """
    Save calibrated data as GeoTIFF.

    Args:
        data (xarray.DataArray): Calibrated data
        output_path (str): Output file path
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    data.rio.to_raster(output_path, dtype='float32', nodata=np.nan)

def create_dummy_calibrated_data(output_path):
    """
    Create dummy calibrated data for prototype when no real data exists.

    Args:
        output_path (str): Output file path
    """
    print("Creating dummy calibrated data for prototype...")

    # Create dummy 1000x1000 RGB image (B04, B03, B02)
    height, width = 1000, 1000
    bands = 3

    # Generate synthetic reflectance data (0-1 range)
    np.random.seed(42)
    data = np.random.rand(bands, height, width).astype(np.float32) * 0.5 + 0.2  # Realistic range

    # Create coordinate system (dummy Alaska region)
    min_lon, min_lat, max_lon, max_lat = -149.5, 64.5, -146.5, 66.0
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    crs = CRS.from_epsg(4326)  # WGS84

    # Create xarray DataArray
    da = xr.DataArray(
        data,
        dims=['band', 'y', 'x'],
        coords={
            'band': [1, 2, 3],  # B04, B03, B02
            'y': np.linspace(max_lat, min_lat, height),
            'x': np.linspace(min_lon, max_lon, width)
        }
    )

    # Set spatial attributes
    da.rio.write_crs(crs, inplace=True)
    da.rio.write_transform(transform, inplace=True)

    # Save
    save_calibrated_data(da, output_path)
    print(f"Saved dummy calibrated data: {output_path}")

def process_scene(input_path, output_path):
    """
    Process a single scene: load, scale, calibrate, save.

    Args:
        input_path (str): Input file path
        output_path (str): Output file path
    """
    if os.path.exists(input_path):
        print(f"Processing: {os.path.basename(input_path)}")

        # Load data
        data = rxr.open_rasterio(input_path, masked=True)

        # Apply scaling
        scaled_data = apply_scaling_factors(data)

        # Apply calibration
        calibrated_data = calibrate_sentinel2(scaled_data)

        # Save
        save_calibrated_data(calibrated_data, output_path)
        print(f"Saved calibrated data: {output_path}")
    else:
        # Create dummy data for prototype
        create_dummy_calibrated_data(output_path)

if __name__ == "__main__":
    # Process all masked bands
    processed_dir = "data/processed"
    calibrated_dir = os.path.join(processed_dir, "calibrated")

    os.makedirs(calibrated_dir, exist_ok=True)

    # Try to find masked files, create dummy if none exist
    masked_files = [f for f in os.listdir(processed_dir) if f.endswith('_masked.tif')] if os.path.exists(processed_dir) else []

    if not masked_files:
        print("No processed data found. Creating dummy calibrated data for prototype.")
        dummy_output = os.path.join(calibrated_dir, "dummy_RGB_calibrated.tif")
        create_dummy_calibrated_data(dummy_output)
    else:
        for masked_file in masked_files:
            input_path = os.path.join(processed_dir, masked_file)
            output_name = masked_file.replace('_masked.tif', '_calibrated.tif')
            output_path = os.path.join(calibrated_dir, output_name)

            process_scene(input_path, output_path)
