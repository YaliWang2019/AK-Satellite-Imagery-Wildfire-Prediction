"""
SAR Processing Script for Sentinel-1 Data

This script processes Sentinel-1 SAR data for fuel moisture and terrain analysis
in wildfire prediction.
"""

import os
import numpy as np
import rasterio
from rasterio.windows import Window
import xarray as xr
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def process_sar_backscatter(sar_path, output_dir="data/processed/sar"):
    """
    Process Sentinel-1 SAR data to extract backscatter coefficients.

    Args:
        sar_path (str): Path to Sentinel-1 GRD product
        output_dir (str): Output directory for processed SAR data

    Returns:
        dict: Processed SAR bands and derived products
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Processing SAR data: {sar_path}")

    # For prototype, create synthetic SAR data
    # In real implementation, this would process actual Sentinel-1 data

    # Create synthetic VV and VH backscatter data
    height, width = 1000, 1000

    # VV polarization (Vertical transmit, Vertical receive)
    vv_backscatter = np.random.normal(-10, 3, (height, width)).astype(np.float32)
    vv_backscatter = np.clip(vv_backscatter, -25, 0)  # Typical SAR range

    # VH polarization (Vertical transmit, Horizontal receive)
    vh_backscatter = np.random.normal(-15, 4, (height, width)).astype(np.float32)
    vh_backscatter = np.clip(vh_backscatter, -30, -5)

    # Calculate polarization ratios
    vv_vh_ratio = vv_backscatter - vh_backscatter

    # Estimate soil moisture proxy from SAR (simplified model)
    # Higher backscatter = drier soil (less moisture absorption)
    soil_moisture_proxy = (vv_backscatter + 25) / 25  # Normalize to 0-1
    soil_moisture_proxy = np.clip(soil_moisture_proxy, 0, 1)

    # Create coordinate system (Alaska region)
    min_lon, min_lat, max_lon, max_lat = -149.5, 64.5, -146.5, 66.0
    transform = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    crs = rasterio.crs.CRS.from_epsg(4326)

    # Save processed SAR products
    products = {}

    # VV backscatter
    vv_path = os.path.join(output_dir, "sar_vv_backscatter.tif")
    with rasterio.open(vv_path, 'w', driver='GTiff', height=height, width=width,
                      count=1, dtype='float32', crs=crs, transform=transform) as dst:
        dst.write(vv_backscatter, 1)
    products['vv_backscatter'] = vv_path

    # VH backscatter
    vh_path = os.path.join(output_dir, "sar_vh_backscatter.tif")
    with rasterio.open(vh_path, 'w', driver='GTiff', height=height, width=width,
                      count=1, dtype='float32', crs=crs, transform=transform) as dst:
        dst.write(vh_backscatter, 1)
    products['vh_backscatter'] = vh_path

    # VV/VH ratio
    ratio_path = os.path.join(output_dir, "sar_vv_vh_ratio.tif")
    with rasterio.open(ratio_path, 'w', driver='GTiff', height=height, width=width,
                      count=1, dtype='float32', crs=crs, transform=transform) as dst:
        dst.write(vv_vh_ratio, 1)
    products['vv_vh_ratio'] = ratio_path

    # Soil moisture proxy
    moisture_path = os.path.join(output_dir, "sar_soil_moisture_proxy.tif")
    with rasterio.open(moisture_path, 'w', driver='GTiff', height=height, width=width,
                      count=1, dtype='float32', crs=crs, transform=transform) as dst:
        dst.write(soil_moisture_proxy, 1)
    products['soil_moisture_proxy'] = moisture_path

    print(f"Saved SAR products to {output_dir}")
    return products

def extract_fuel_moisture_features(sar_products):
    """
    Extract fuel moisture related features from SAR data.

    Args:
        sar_products (dict): Processed SAR products

    Returns:
        dict: Fuel moisture features
    """
    features = {}

    # Load SAR data
    with rasterio.open(sar_products['vv_backscatter']) as vv_src:
        vv_data = vv_src.read(1)

    with rasterio.open(sar_products['vh_backscatter']) as vh_src:
        vh_data = vh_src.read(1)

    with rasterio.open(sar_products['soil_moisture_proxy']) as sm_src:
        sm_data = sm_src.read(1)

    # Calculate fuel moisture indicators
    # High backscatter = dry fuel (high fire risk)
    # Low backscatter = moist fuel (low fire risk)

    # Fuel dryness index (higher = drier = higher risk)
    fuel_dryness = (vv_data + 25) / 25  # Normalize
    fuel_dryness = np.clip(fuel_dryness, 0, 1)

    # Vegetation moisture proxy
    veg_moisture = 1 - fuel_dryness  # Inverse relationship

    # Terrain correction proxy (simplified)
    # In real implementation, would use DEM for terrain correction
    terrain_corrected_vv = vv_data + np.random.normal(0, 1, vv_data.shape)

    features['fuel_dryness_index'] = fuel_dryness
    features['vegetation_moisture'] = veg_moisture
    features['terrain_corrected_vv'] = terrain_corrected_vv
    features['soil_moisture_proxy'] = sm_data

    return features

def create_sar_composite(sar_features, output_path):
    """
    Create a composite SAR product for wildfire risk assessment.

    Args:
        sar_features (dict): Extracted SAR features
        output_path (str): Output path for composite
    """
    # Stack features into multi-band composite
    composite_data = np.stack([
        sar_features['fuel_dryness_index'],
        sar_features['vegetation_moisture'],
        sar_features['soil_moisture_proxy']
    ], axis=0)

    # Create coordinate system
    height, width = composite_data.shape[1], composite_data.shape[2]
    min_lon, min_lat, max_lon, max_lat = -149.5, 64.5, -146.5, 66.0
    transform = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    crs = rasterio.crs.CRS.from_epsg(4326)

    # Save composite
    with rasterio.open(output_path, 'w', driver='GTiff', height=height, width=width,
                      count=3, dtype='float32', crs=crs, transform=transform) as dst:
        dst.write(composite_data)
        dst.set_band_description(1, 'Fuel Dryness Index')
        dst.set_band_description(2, 'Vegetation Moisture')
        dst.set_band_description(3, 'Soil Moisture Proxy')

    print(f"Saved SAR composite: {output_path}")

if __name__ == "__main__":
    # Process SAR data for prototype
    print("Processing SAR data for wildfire prediction...")

    # Create synthetic SAR products
    sar_products = process_sar_backscatter("dummy_sar_product")

    # Extract fuel moisture features
    sar_features = extract_fuel_moisture_features(sar_products)

    # Create composite for model input
    create_sar_composite(sar_features, "data/composites/SAR_fuel_moisture_composite.tif")

    print("SAR processing complete!")
