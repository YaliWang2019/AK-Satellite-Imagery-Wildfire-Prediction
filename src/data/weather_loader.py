"""
Weather Data Loader.

This module provides functionality for loading weather data from various sources
including ERA5 reanalysis and NOAA weather services.

Weather variables used for wildfire prediction:
- Temperature (2m)
- Relative humidity
- Wind speed and direction
- Precipitation
- Lightning activity
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr


class WeatherDataLoader:
    """
    Load and manage weather data for wildfire prediction.
    
    This class handles loading weather data from ERA5 reanalysis and other
    weather services. Weather data is crucial for predicting fire risk as
    it provides information about moisture, temperature, and wind conditions.
    
    Attributes:
        data_dir: Base directory for weather data
        default_crs: Default coordinate reference system
    
    Example:
        >>> loader = WeatherDataLoader(data_dir="./data/weather")
        >>> weather = loader.load_era5(
        ...     bounds=(-152, 64, -150, 65),
        ...     date_range=("2023-06-01", "2023-08-31")
        ... )
    """
    
    # Default CRS for Alaska (Alaska Albers)
    DEFAULT_CRS = "EPSG:3338"
    
    # Weather variables from ERA5
    ERA5_VARIABLES = {
        "temperature_2m": "2m temperature (K)",
        "relative_humidity": "2m relative humidity (%)",
        "dewpoint_2m": "2m dewpoint temperature (K)",
        "wind_speed_10m": "10m wind speed (m/s)",
        "wind_direction_10m": "10m wind direction (degrees)",
        "precipitation": "Total precipitation (m)",
        "surface_pressure": "Surface pressure (Pa)",
    }
    
    def __init__(
        self,
        data_dir: Union[str, Path] = "./data/weather",
        crs: str = DEFAULT_CRS,
    ):
        """
        Initialize the weather data loader.
        
        Args:
            data_dir: Base directory for weather data
            crs: Default coordinate reference system
        """
        self.data_dir = Path(data_dir)
        self.crs = crs
        self._create_directories()
    
    def _create_directories(self) -> None:
        """Create weather data directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_era5(
        self,
        bounds: Tuple[float, float, float, float],
        date_range: Tuple[str, str],
        variables: Optional[List[str]] = None,
    ) -> xr.Dataset:
        """
        Load ERA5 reanalysis data for a geographic region.
        
        Note: This is a placeholder. Actual implementation requires
        accessing the ECMWF API or using pre-downloaded CDS data.
        
        Args:
            bounds: Geographic bounds (lon_min, lat_min, lon_max, lat_max)
            date_range: Start and end dates as strings
            variables: List of ERA5 variables to load
        
        Returns:
            xarray Dataset with weather variables
        
        Example:
            >>> ds = loader.load_era5(
            ...     bounds=(-152, 64, -150, 65),
            ...     date_range=("2023-06-01", "2023-08-31"),
            ...     variables=["temperature_2m", "relative_humidity"]
            ... )
        """
        # Default to all variables if not specified
        if variables is None:
            variables = list(self.ERA5_VARIABLES.keys())
        
        # This is a placeholder - actual implementation would use
        # cdsapi or we would load pre-downloaded NetCDF files
        raise NotImplementedError(
            "ERA5 loading requires ECMWF API access. "
            "Use pre-downloaded data or set up CDS API credentials."
        )
    
    def load_from_netcdf(
        self,
        path: Union[str, Path],
        bounds: Optional[Tuple[float, float, float, float]] = None,
        time_range: Optional[Tuple[str, str]] = None,
    ) -> xr.Dataset:
        """
        Load weather data from a NetCDF file.
        
        Args:
            path: Path to NetCDF file
            bounds: Optional geographic bounds for subsetting
            time_range: Optional (start, end) for temporal subsetting
        
        Returns:
            xarray Dataset with weather data
        
        Example:
            >>> ds = loader.load_from_netcdf("era5_2023.nc")
            >>> print(ds)
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Weather data file not found: {path}")
        
        # Open dataset
        ds = xr.open_dataset(path)
        
        # Subset by bounds if provided
        if bounds is not None:
            lon_min, lat_min, lon_max, lat_max = bounds
            ds = ds.sel(
                longitude=slice(lon_min, lon_max),
                latitude=slice(lat_max, lat_min)  # Lat is descending
            )
        
        # Subset by time if provided
        if time_range is not None:
            ds = ds.sel(time=slice(time_range[0], time_range[1]))
        
        return ds
    
    def compute_fire_weather_index(
        self,
        temperature: np.ndarray,
        humidity: np.ndarray,
        wind_speed: np.ndarray,
        precipitation: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute a simple fire weather index.
        
        This is a basic FWI-like index. For production use, consider
        implementing the full FWI system or using established indices.
        
        Args:
            temperature: Temperature in Celsius
            humidity: Relative humidity in percent
            wind_speed: Wind speed in m/s
            precipitation: Optional precipitation in mm
        
        Returns:
            Fire weather index (higher = more fire risk)
        """
        # Normalize inputs to 0-1 range
        temp_norm = np.clip((temperature - 0) / 40, 0, 1)  # 0-40C
        humidity_norm = np.clip((100 - humidity) / 100, 0, 1)  # 0-100%
        wind_norm = np.clip(wind_speed / 30, 0, 1)  # 0-30 m/s
        
        # Simple FWI calculation (this is a placeholder)
        # Higher temp, lower humidity, higher wind = higher risk
        fwi = (temp_norm * 0.3 + humidity_norm * 0.3 + wind_norm * 0.4)
        
        # Adjust for recent precipitation (reduces risk)
        if precipitation is not None:
            precip_factor = np.clip(precipitation / 10, 0, 1)
            fwi = fwi * (1 - precip_factor * 0.5)
        
        return fwi
    
    def resample_to_daily(
        self,
        ds: xr.Dataset,
        agg_method: str = "mean",
    ) -> xr.Dataset:
        """
        Resample sub-daily weather data to daily values.
        
        Args:
            ds: Hourly or sub-daily weather dataset
            agg_method: Aggregation method ("mean", "max", "min", "sum")
        
        Returns:
            Daily aggregated dataset
        
        Example:
            >>> daily = loader.resample_to_daily(hourly_ds, "mean")
        """
        valid_methods = ["mean", "max", "min", "sum", "std"]
        if agg_method not in valid_methods:
            raise ValueError(f"Invalid method. Choose from {valid_methods}")
        
        # Resample to daily
        daily = ds.resample(time="D").reduce(
            getattr(np, agg_method)
        )
        
        return daily
    
    def extract_point_data(
        self,
        ds: xr.Dataset,
        lon: float,
        lat: float,
    ) -> pd.DataFrame:
        """
        Extract time series data for a specific location.
        
        Args:
            ds: Weather dataset with coordinates
            lon: Longitude
            lat: Latitude
        
        Returns:
            DataFrame with time series data
        
        Example:
            >>> df = loader.extract_point_data(ds, -151.5, 64.5)
            >>> df.head()
        """
        # Find nearest point
        point = ds.sel(longitude=lon, latitude=lat, method="nearest")
        
        # Convert to DataFrame
        df = point.to_dataframe()
        
        return df
    
    def validate_dataset(self, ds: xr.Dataset) -> bool:
        """
        Validate weather dataset has required variables.
        
        Args:
            ds: xarray Dataset to validate
        
        Returns:
            True if valid
        
        Raises:
            ValueError: If dataset is invalid
        """
        required_dims = ["time", "latitude", "longitude"]
        
        for dim in required_dims:
            if dim not in ds.dims:
                raise ValueError(f"Missing required dimension: {dim}")
        
        return True
    
    @staticmethod
    def get_variable_info(variable: str) -> str:
        """
        Get description of a weather variable.
        
        Args:
            variable: Variable name
        
        Returns:
            Variable description
        """
        return WeatherDataLoader.ERA5_VARIABLES.get(
            variable, "Unknown variable"
        )
