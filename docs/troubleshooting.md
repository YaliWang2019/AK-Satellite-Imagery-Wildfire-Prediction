# Troubleshooting Guide

This guide helps resolve common issues encountered while working with the Alaska Wildfire Prediction project.

## Table of Contents
- [Installation Issues](#installation-issues)
- [GDAL Configuration Problems](#gdal-configuration-problems)
- [Data Download Issues](#data-download-issues)
- [Memory and Performance](#memory-and-performance)
- [Coordinate Reference System Errors](#coordinate-reference-system-errors)
- [Model Training Issues](#model-training-issues)
- [Common Pitfalls](#common-pitfalls)

---

## Installation Issues

### Python Version Compatibility
**Problem:** Dependency conflicts with Python version

**Solution:**
```bash
# Use Python 3.9 (recommended)
conda create -n wildfire-prediction python=3.9
conda activate wildfire-prediction
```

### Conda Environment Activation Fails
**Problem:** `conda: command not found` on Windows

**Solution:**
```bash
# Install Miniconda or Anaconda
# Or use PowerShell: conda Initialize
```

### Package Installation Fails
**Problem:** `pip install` fails for geospatial packages

**Solution:** Install GDAL via conda first:
```bash
conda install -c conda-forge gdal rasterio geopandas xarray
pip install -r requirements.txt
```

---

## GDAL Configuration Problems

### GDAL Not Found
**Problem:** `ImportError: DLL load failed` or `gdal-config: command not found`

**Windows:**
```bash
conda install -c conda-forge gdal
```

**Linux:**
```bash
sudo apt-get install libgdal-dev
export GDAL_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/libgdal.so
```

**macOS:**
```bash
brew install gdal
export GDAL_LIBRARY_PATH=/usr/local/lib/libgdal.dylib
```

### GDAL Version Mismatch
**Problem:** Version conflicts between system GDAL and Python bindings

**Solution:** Ensure matching versions:
```bash
# Check GDAL version
gdal-config --version

# Install matching Python bindings
pip install GDAL==$(gdal-config --version)
```

### Rasterio CRS Definition Issues
**Problem:** `CRSError: Invalid CRS` when defining projections

**Solution:** Use EPSG codes directly:
```python
from pyproj import CRS
crs = CRS.from_epsg(3338)  # Alaska Albers
# Instead of: CRS.from_proj4("+proj=aea +...")
```

---

## Data Download Issues

### Copernicus Data Space Authentication Failed
**Problem:** Cannot download Sentinel data from Copernicus

**Solution:**
1. Register at https://dataspace.copernicus.eu/
2. Update `.env` file:
```bash
COPERNICUS_USERNAME=your_email
COPERNICUS_PASSWORD=your_password
```
3. Verify credentials:
```python
from sentinelsat import SentinelAPI
api = SentinelAPI('your_email', 'your_password')
print(api.query())
```

### API Rate Limiting
**Problem:** Too many requests causing 429 errors

**Solution:**
```python
import time
from sentinelsat import SentinelAPI

api = SentinelAPI('user', 'pass')

# Add delays between requests
for product in products:
    time.sleep(2)  # Wait 2 seconds
    api.download(product)
```

### Incomplete Downloads
**Problem:** Downloaded files are corrupted or partial

**Solution:**
```python
# Use check integrity option
api.download(product_id, checkIntegrity=True)

# Or re-download
api.download(product_id, redownload=True)
```

---

## Memory and Performance

### Out of Memory (OOM) Errors
**Problem:** Processing large satellite images crashes

**Solutions:**

1. **Use chunked processing with xarray:**
```python
import xarray as xr

ds = xr.open_dataset("large_file.nc", chunks={"x": 1000, "y": 1000})
```

2. **Reduce resolution:**
```python
import rasterio

with rasterio.open("input.tif") as src:
    # Downsample by factor of 2
    data = src.read(
        out_shape=(src.count, src.height // 2, src.width // 2),
        resampling=rasterio.enums.Resampling.bilinear
    )
```

3. **Process in tiles:**
```python
from rasterio.windows import Window

window = Window(col_off, row_off, width, height)
with rasterio.open("input.tif") as src:
    data = src.read(window=window)
```

### Slow Processing
**Problem:** Geospatial operations take very long

**Solutions:**
1. Use `rasterio` with GDAL VSI virtual files for efficiency
2. Process only necessary bands: `bands = [1, 2, 3, 4, 8, 11]`
3. Use NumPy vectorized operations instead of loops
4. Enable parallel processing with Dask:
```python
import dask.array as da
import xarray as xr

ds = xr.open_dataset("data.nc", engine="dask")
```

---

## Coordinate Reference System Errors

### CRS Mismatch Between Layers
**Problem:** Layers don't align when叠加

**Solution:**
```python
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

def align_crs(source_path, target_crs="EPSG:3338"):
    """Reproject raster to target CRS."""
    with rasterio.open(source_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds
        )
        
        kwargs = src.meta.copy()
        kwargs.update({
            'crs': target_crs,
            'transform': transform,
            'width': width,
            'height': height
        })
        
        return kwargs  # Use for reprojection
```

### Wrong Coordinate Order
**Problem:** (lon, lat) vs (lat, lon) confusion

**Solution:**
```python
# Always use (x, y) = (longitude, latitude) order
# EPSG:4326: (longitude, latitude)
# Projected CRS: (easting, northing)

# For GeoTIFF: (column, row) = (x, y)
```

### Missing CRS Definition
**Problem:** Raster has no CRS metadata

**Solution:**
```python
import rasterio

with rasterio.open("input.tif") as src:
    # Check current CRS
    print(src.crs)
    
# Assign CRS if missing
with rasterio.open("input.tif", "r+") as src:
    src.crs = "EPSG:3338"
```

---

## Model Training Issues

### CUDA Out of Memory
**Problem:** GPU runs out of memory during training

**Solutions:**
```python
# Reduce batch size
batch_size = 4  # Instead of 32

# Enable gradient checkpointing
model.gradient_checkpointing_enable()

# Clear cache
torch.cuda.empty_cache()
```

### DataLoader Workers Frozen
**Problem:** Data loading hangs

**Solution:**
```python
# Set num_workers=0 for debugging
loader = DataLoader(dataset, num_workers=0, pin_memory=True)
```

### NaN Losses
**Problem:** Training loss becomes NaN

**Solutions:**
1. Check data normalization:
```python
# Use proper scaling
mean = [0.485, 0.456, 0.406]  # ImageNet mean
std = [0.229, 0.224, 0.225]  # ImageNet std
```

2. Adjust learning rate:
```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
```

3. Add gradient clipping:
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

## Common Pitfalls

### Pitfall 1: Forgetting to Close Raster Datasets
**Wrong:**
```python
src = rasterio.open("input.tif")
data = src.read()  # Multiple operations
# Forgot to close!
```

**Correct:**
```python
with rasterio.open("input.tif") as src:
    data = src.read()
# Automatically closed
```

### Pitfall 2: Hardcoding Paths
**Wrong:**
```python
data = open("C:/Users/name/data/file.tif")
```

**Correct:**
```python
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
data_path = DATA_DIR / "raw" / "file.tif"
```

### Pitfall 3: Ignoring NoData Values
**Wrong:**
```python
mean_value = np.mean(raster_data)
```

**Correct:**
```python
with rasterio.open("input.tif") as src:
    data = src.read()
    nodata = src.nodata
    
if nodata is not None:
    data = np.where(data == nodata, np.nan, data)
    mean_value = np.nanmean(data)
```

### Pitfall 4: Not Validating Input Data
**Wrong:**
```python
def process_image(path):
    return some_function(path)  # No validation
```

**Correct:**
```python
def validate_raster(path):
    """Validate raster file before processing."""
    try:
        with rasterio.open(path) as src:
            assert src.count > 0, "No bands found"
            assert src.width > 0 and src.height > 0, "Invalid dimensions"
            assert src.crs is not None, "No CRS defined"
        return True
    except Exception as e:
        raise ValueError(f"Invalid raster: {e}")

def process_image(path):
    validate_raster(path)
    # Continue processing...
```

### Pitfall 5: Mixing Array Indexing with Geo Coordinates
**Wrong:**
```python
# Trying to use lat/lon with array indexing
lat = 64.5
lon = -152.5
value = data[lat, lon]  # Wrong!
```

**Correct:**
```python
from rasterio.windows import from_bounds

with rasterio.open("input.tif") as src:
    # Get window for geographic bounds
    window = from_bounds(lon_min, lat_min, lon_max, lat_max, src.transform)
    
    # Read data in that window
    data = src.read(window=window)
```

### Pitfall 6: Not Using Virtual Environments
**Wrong:** Installing packages system-wide

**Correct:**
```bash
# Always use isolated environments
conda create -n wildfire-prediction python=3.9
conda activate wildfire-prediction
pip install -r requirements.txt
```

---

## Getting Help

If you encounter issues not covered here:

1. **Check GitHub Issues:** https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/issues
2. **Ask on Discussions:** https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/discussions
3. **Contact Mentors:**
   - Yali Wang: ywang35@alaska.edu
   - Arghya Kusum Das: akdas@alaska.edu

---

## Debugging Tips

### Enable Verbose Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Check Environment Variables
```python
import os
print("DATA_DIR:", os.getenv("DATA_DIR"))
print("COPERNICUS_USERNAME:", os.getenv("COPERNICUS_USERNAME"))
```

### Verify Package Versions
```python
import rasterio
import geopandas
import torch

print(f"rasterio: {rasterio.__version__}")
print(f"geopandas: {geopandas.__version__}")
print(f"torch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```
