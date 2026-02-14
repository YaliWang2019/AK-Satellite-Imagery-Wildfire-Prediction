"""
Cloud Filtering Script for Sentinel-2 Imagery

This script uses the Scene Classification (SCL) band to create boolean masks
for removing clouds, shadows, snow, and other unwanted features.
"""

import os
import numpy as np
import rioxarray as rxr
import xarray as xr
from rasterio.enums import Resampling
import matplotlib.pyplot as plt

# SCL class values (Sentinel-2 L2A)
SCL_CLASSES = {
    0: "NO_DATA",
    1: "SATURATED_OR_DEFECTIVE",
    2: "DARK_AREA_PIXELS",
    3: "CLOUD_SHADOWS",
    4: "VEGETATION",
    5: "NOT_VEGETATED",
    6: "WATER",
    7: "UNCLASSIFIED",
    8: "CLOUD_MEDIUM_PROBABILITY",
    9: "CLOUD_HIGH_PROBABILITY",
    10: "THIN_CIRRUS",
    11: "SNOW"
}

# Classes to mask out (clouds, shadows, snow)
MASK_CLASSES = [0, 1, 3, 8, 9, 10, 11]

def load_sentinel2_data(product_path, bands=['B04', 'B08', 'SCL']):
    """
    Load Sentinel-2 bands and SCL from a product directory.

    Args:
        product_path (str): Path to Sentinel-2 SAFE product directory
        bands (list): List of bands to load

    Returns:
        dict: Dictionary of loaded bands as xarray DataArrays
    """
    granule_path = os.path.join(product_path, 'GRANULE')
    tile_path = os.listdir(granule_path)[0]
    img_data_path = os.path.join(granule_path, tile_path, 'IMG_DATA', 'R10m')

    data = {}
    for band in bands:
        if band == 'SCL':
            scl_path = os.path.join(img_data_path.replace('R10m', 'R20m'),
                                   f"{os.path.basename(product_path).split('_')[1]}_{os.path.basename(product_path).split('_')[2]}_{band}_20m.jp2")
        else:
            band_path = os.path.join(img_data_path,
                                    f"{os.path.basename(product_path).split('_')[1]}_{os.path.basename(product_path).split('_')[2]}_{band}_10m.jp2")

        if os.path.exists(band_path):
            data[band] = rxr.open_rasterio(band_path, masked=True)
        elif band == 'SCL' and os.path.exists(scl_path):
            data[band] = rxr.open_rasterio(scl_path, masked=True)

    return data

def create_cloud_mask(scl_data):
    """
    Create a boolean mask to remove clouds, shadows, snow, etc.

    Args:
        scl_data (xarray.DataArray): Scene Classification Layer

    Returns:
        xarray.DataArray: Boolean mask (True for valid pixels)
    """
    # Create mask for unwanted classes
    mask = ~np.isin(scl_data.values, MASK_CLASSES)

    # Create xarray DataArray for the mask
    cloud_mask = xr.DataArray(
        mask,
        dims=scl_data.dims,
        coords=scl_data.coords,
        attrs=scl_data.attrs
    )

    return cloud_mask

def apply_cloud_mask(data, mask):
    """
    Apply cloud mask to reflectance data.

    Args:
        data (xarray.DataArray): Reflectance data
        mask (xarray.DataArray): Boolean mask

    Returns:
        xarray.DataArray: Masked data
    """
    # Resample mask to match data resolution if needed
    if data.rio.resolution() != mask.rio.resolution():
        mask = mask.rio.reproject_match(data, resampling=Resampling.nearest)

    # Apply mask
    masked_data = data.where(mask, np.nan)

    return masked_data

def save_geotiff(data, output_path, nodata=np.nan):
    """
    Save xarray DataArray as GeoTIFF.

    Args:
        data (xarray.DataArray): Data to save
        output_path (str): Output file path
        nodata: NoData value
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    data.rio.to_raster(output_path, nodata=nodata)

def process_scene(product_path, output_dir="data/processed"):
    """
    Process a single Sentinel-2 scene: load data, create mask, apply mask.

    Args:
        product_path (str): Path to Sentinel-2 SAFE product
        output_dir (str): Output directory
    """
    print(f"Processing scene: {os.path.basename(product_path)}")

    # Load data
    data = load_sentinel2_data(product_path)

    if 'SCL' not in data:
        print("SCL band not found, skipping cloud masking")
        return

    # Create cloud mask
    cloud_mask = create_cloud_mask(data['SCL'])

    # Apply mask to reflectance bands
    masked_bands = {}
    for band in ['B04', 'B08']:
        if band in data:
            masked_bands[band] = apply_cloud_mask(data[band], cloud_mask)

    
    scene_name = os.path.basename(product_path).replace('.SAFE', '')
    for band, masked_data in masked_bands.items():
        output_path = os.path.join(output_dir, f"{scene_name}_{band}_masked.tif")
        save_geotiff(masked_data, output_path)
        print(f"Saved masked {band}: {output_path}")

    
    mask_path = os.path.join(output_dir, f"{scene_name}_cloud_mask.tif")
    save_geotiff(cloud_mask.astype(np.uint8), mask_path, nodata=255)
    print(f"Saved cloud mask: {mask_path}")

if __name__ == "__main__":
    
    sentinel_dir = "data/sentinel2"
    products = [os.path.join(sentinel_dir, p) for p in os.listdir(sentinel_dir) if p.endswith('.SAFE')]

    for product in products:
        process_scene(product)
