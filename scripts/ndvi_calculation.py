"""
NDVI Calculation Script for Sentinel-2 Imagery

This script computes NDVI = (NIR - Red) / (NIR + Red) per-pixel using
Sentinel-2 B08 (NIR) and B04 (Red) bands. Stores NDVI as GeoTIFF.
"""

import os
import numpy as np
import rioxarray as rxr
import xarray as xr
import glob

def calculate_ndvi(red_band, nir_band):
    """
    Calculate NDVI from Red and NIR bands.

    Args:
        red_band (xarray.DataArray): Red band (B04)
        nir_band (xarray.DataArray): NIR band (B08)

    Returns:
        xarray.DataArray: NDVI values
    """
    # Ensure bands have the same spatial extent and resolution
    if red_band.rio.resolution() != nir_band.rio.resolution():
        nir_band = nir_band.rio.reproject_match(red_band, resampling=rxr.enums.Resampling.bilinear)

    # Calculate NDVI
    ndvi = (nir_band - red_band) / (nir_band + red_band)

    # Clip values to [-1, 1] range
    ndvi = np.clip(ndvi, -1, 1)

    return ndvi

def save_geotiff(data, output_path, nodata=np.nan):
    """
    Save xarray DataArray as GeoTIFF.

    Args:
        data (xarray.DataArray): Data to save
        output_path (str): Output file path
        nodata: NoData value
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    data.rio.to_raster(output_path, nodata=nodata, driver='GTiff', dtype='float32')

def process_scene_for_ndvi(product_path, output_dir="data/processed"):
    """
    Process a single Sentinel-2 scene to calculate NDVI.

    Args:
        product_path (str): Path to Sentinel-2 SAFE product
        output_dir (str): Output directory
    """
    print(f"Calculating NDVI for scene: {os.path.basename(product_path)}")

    # Load masked bands (assuming cloud filtering has been applied)
    scene_name = os.path.basename(product_path).replace('.SAFE', '')
    red_path = os.path.join(output_dir, f"{scene_name}_B04_masked.tif")
    nir_path = os.path.join(output_dir, f"{scene_name}_B08_masked.tif")

    if not os.path.exists(red_path) or not os.path.exists(nir_path):
        print(f"Masked bands not found for {scene_name}, skipping NDVI calculation")
        return

    # Load bands
    red_band = rxr.open_rasterio(red_path, masked=True)
    nir_band = rxr.open_rasterio(nir_path, masked=True)

    # Calculate NDVI
    ndvi = calculate_ndvi(red_band, nir_band)

    # Save NDVI
    ndvi_path = os.path.join(output_dir, f"{scene_name}_NDVI.tif")
    save_geotiff(ndvi, ndvi_path)
    print(f"Saved NDVI: {ndvi_path}")

def batch_process_ndvi(input_dir="data/sentinel2", output_dir="data/processed"):
    """
    Batch process all Sentinel-2 scenes for NDVI calculation.

    Args:
        input_dir (str): Directory containing Sentinel-2 products
        output_dir (str): Output directory
    """
    products = [os.path.join(input_dir, p) for p in os.listdir(input_dir) if p.endswith('.SAFE')]

    for product in products:
        process_scene_for_ndvi(product, output_dir)

def create_mosaic(ndvi_files, output_path):
    """
    Create a mosaic from multiple NDVI GeoTIFFs.

    Args:
        ndvi_files (list): List of NDVI file paths
        output_path (str): Output mosaic path
    """
    if not ndvi_files:
        print("No NDVI files found for mosaicking")
        return

    # Open all NDVI files
    ndvi_datasets = [rxr.open_rasterio(f, masked=True) for f in ndvi_files]

    # Merge datasets (simple mosaic, no advanced compositing)
    mosaic = xr.concat(ndvi_datasets, dim='band').max(dim='band')

    # Save mosaic
    save_geotiff(mosaic, output_path)
    print(f"Saved NDVI mosaic: {output_path}")

if __name__ == "__main__":
    # Batch process NDVI
    batch_process_ndvi()

    # Create mosaic from all NDVI files
    ndvi_files = glob.glob("data/processed/*_NDVI.tif")
    if ndvi_files:
        create_mosaic(ndvi_files, "data/processed/NDVI_mosaic.tif")
