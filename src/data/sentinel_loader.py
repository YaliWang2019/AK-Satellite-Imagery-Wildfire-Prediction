"""
Sentinel Satellite Data Loader.

This module provides functionality for downloading and loading Sentinel-1 and
Sentinel-2 satellite data from the Copernicus Data Space Ecosystem.

Sentinel-1: Synthetic Aperture Radar (SAR) - all-weather, day/night imaging
Sentinel-2: Multispectral optical imagery - high resolution visible/NIR/SWIR

Example:
    >>> loader = SentinelDataLoader()
    >>> products = loader.search(
    ...     bbox=(-152, 64, -150, 65),
    ...     date=("2023-06-01", "2023-08-31"),
    ...     platform="SENTINEL-2"
    ... )
    >>> loader.download(products[0], "./data/raw")
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import rasterio
from rasterio.windows import Window
from sentinelsat import SentinelAPI, GeoJSONWaypointIterator


class SentinelDataLoader:
    """
    Load and manage Sentinel satellite imagery data.
    
    This class handles authentication with the Copernicus Data Space Ecosystem,
    searching for products, downloading data, and loading raster files.
    
    Attributes:
        api: SentinelAPI instance for data access
        data_dir: Base directory for storing downloaded data
    
    Example:
        >>> loader = SentinelDataLoader(data_dir="./data")
        >>> loader.authenticate()
        >>> products = loader.search(bbox=(-152, 64, -150, 65), date=("2023-01", "2023-12"))
    """
    
    # Default bands for Sentinel-2
    DEFAULT_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
    
    # Band descriptions
    BAND_DESCRIPTIONS = {
        "B01": "Coastal aerosol (443 nm)",
        "B02": "Blue (490 nm)",
        "B03": "Green (560 nm)",
        "B04": "Red (665 nm)",
        "B05": "Vegetation Red Edge (705 nm)",
        "B06": "Vegetation Red Edge (740 nm)",
        "B07": "Vegetation Red Edge (783 nm)",
        "B08": "NIR (842 nm)",
        "B8A": "Vegetation Red Edge (865 nm)",
        "B09": "Water Vapour (945 nm)",
        "B10": "SWIR Cirrus (1375 nm)",
        "B11": "SWIR (1610 nm)",
        "B12": "SWIR (2190 nm)",
    }
    
    def __init__(
        self,
        data_dir: Union[str, Path] = "./data",
        username: Optional[str] = None,
        password: Optional[str] = None,
    ):
        """
        Initialize the Sentinel data loader.
        
        Args:
            data_dir: Base directory for storing satellite data
            username: Copernicus Data Space username (reads from env if None)
            password: Copernicus Data Space password (reads from env if None)
        """
        self.data_dir = Path(data_dir)
        self.username = username or os.getenv("COPERNICUS_USERNAME")
        self.password = password or os.getenv("COPERNICUS_PASSWORD")
        self.api: Optional[SentinelAPI] = None
        
        # Ensure data directories exist
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self._create_directories()
    
    def _create_directories(self) -> None:
        """Create necessary data directories if they don't exist."""
        for directory in [self.raw_dir, self.processed_dir]:
            directory.mkdir(parents=True, exist_ok=True)
    
    def authenticate(self) -> None:
        """
        Authenticate with Copernicus Data Space Ecosystem.
        
        Raises:
            ValueError: If username or password is not set
            RuntimeError: If authentication fails
        """
        if not self.username or not self.password:
            raise ValueError(
                "Copernicus credentials required. Set COPERNICUS_USERNAME "
                "and COPERNICUS_PASSWORD environment variables or pass them directly."
            )
        
        try:
            self.api = SentinelAPI(self.username, self.password)
        except Exception as e:
            raise RuntimeError(f"Authentication failed: {e}")
    
    def search(
        self,
        bbox: Tuple[float, float, float, float],
        date: Union[str, Tuple[str, str]],
        platform: str = "SENTINEL-2",
        cloud_cover: Optional[int] = None,
        **kwargs
    ) -> Dict:
        """
        Search for Sentinel products matching criteria.
        
        Args:
            bbox: Bounding box as (lon_min, lat_min, lon_max, lat_max)
            date: Acquisition date(s). Can be single date or tuple (start, end)
            platform: Satellite platform ("SENTINEL-1" or "SENTINEL-2")
            cloud_cover: Maximum cloud cover percentage (Sentinel-2 only)
            **kwargs: Additional search parameters passed to SentinelAPI
        
        Returns:
            Dictionary of matching products with UUID as key
        
        Example:
            >>> # Search Sentinel-2 with cloud cover filter
            >>> products = loader.search(
            ...     bbox=(-152, 64, -150, 65),
            ...     date=("2023-06-01", "2023-08-31"),
            ...     platform="SENTINEL-2",
            ...     cloud_cover=20
            ... )
        """
        if self.api is None:
            self.authenticate()
        
        # Format date string
        if isinstance(date, tuple):
            date_str = f"{date[0]}T000000Z/{date[1]}T235959Z"
        else:
            date_str = date
        
        # Build query
        query_kwargs = {
            "platform": platform,
            "date": date_str,
            "bbox": bbox,
        }
        
        if cloud_cover is not None and platform == "SENTINEL-2":
            query_kwargs["cloudcoverpercentage"] = (0, cloud_cover)
        
        # Add any additional parameters
        query_kwargs.update(kwargs)
        
        return self.api.query(**query_kwargs)
    
    def download(
        self,
        product_id: str,
        output_dir: Optional[Union[str, Path]] = None,
        check_integrity: bool = True,
    ) -> Path:
        """
        Download a Sentinel product.
        
        Args:
            product_id: Product UUID or identifier
            output_dir: Output directory (defaults to raw data directory)
            check_integrity: Verify download integrity
        
        Returns:
            Path to downloaded file
        """
        if self.api is None:
            self.authenticate()
        
        output_dir = Path(output_dir) if output_dir else self.raw_dir
        
        try:
            path = self.api.download(product_id, output_dir, check_integrity)
            return Path(path)
        except Exception as e:
            raise RuntimeError(f"Download failed: {e}")
    
    def load_raster(
        self,
        path: Union[str, Path],
        bands: Optional[List[int]] = None,
        window: Optional[Window] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Load raster data from a GeoTIFF file.
        
        Args:
            path: Path to GeoTIFF file
            bands: List of band indices to read (1-indexed)
            window: Optional window for partial reading
        
        Returns:
            Tuple of (data array, metadata dictionary)
        
        Example:
            >>> data, meta = loader.load_raster("sentinel2.tif", bands=[1, 2, 3])
            >>> print(f"Shape: {data.shape}, CRS: {meta['crs']}")
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Raster file not found: {path}")
        
        with rasterio.open(path) as src:
            # Select bands
            if bands is None:
                bands = list(range(1, src.count + 1))
            
            # Read data
            if window is not None:
                data = src.read(bands, window=window)
            else:
                data = src.read(bands)
            
            # Get metadata
            metadata = {
                "crs": src.crs,
                "transform": src.transform,
                "bounds": src.bounds,
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "nodata": src.nodata,
                "driver": src.driver,
            }
        
        return data, metadata
    
    def load_tile(
        self,
        path: Union[str, Path],
        bounds: Tuple[float, float, float, float],
    ) -> Tuple[np.ndarray, Dict]:
        """
        Load a geographic subset of a raster.
        
        Args:
            path: Path to GeoTIFF file
            bounds: Geographic bounds (lon_min, lat_min, lon_max, lat_max)
        
        Returns:
            Tuple of (subset data, metadata)
        """
        path = Path(path)
        
        with rasterio.open(path) as src:
            # Create window from bounds
            window = src.window(*bounds)
            
            # Read subset
            data = src.read(window=window)
            
            # Update transform for subset
            window_transform = src.window_transform(window)
            
            metadata = {
                "crs": src.crs,
                "transform": window_transform,
                "bounds": bounds,
                "width": window.width,
                "height": window.height,
                "count": src.count,
                "nodata": src.nodata,
            }
        
        return data, metadata
    
    def validate_raster(self, path: Union[str, Path]) -> bool:
        """
        Validate a raster file before processing.
        
        Args:
            path: Path to raster file
        
        Returns:
            True if valid, raises ValueError otherwise
        """
        path = Path(path)
        
        if not path.exists():
            raise ValueError(f"File does not exist: {path}")
        
        try:
            with rasterio.open(path) as src:
                if src.count <= 0:
                    raise ValueError("Raster has no bands")
                if src.width <= 0 or src.height <= 0:
                    raise ValueError("Invalid raster dimensions")
                if src.crs is None:
                    raise ValueError("No CRS defined")
        except rasterio.errors.RasterioError as e:
            raise ValueError(f"Invalid raster file: {e}")
        
        return True
    
    @staticmethod
    def get_band_info(band_id: str) -> str:
        """
        Get information about a Sentinel-2 band.
        
        Args:
            band_id: Band identifier (e.g., "B04", "B08")
        
        Returns:
            Band description string
        """
        return SentinelDataLoader.BAND_DESCRIPTIONS.get(
            band_id, "Unknown band"
        )
