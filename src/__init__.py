"""
Alaska Wildfire Prediction - Data Loading Module

This module provides utilities for loading and preprocessing satellite imagery
and weather data for wildfire prediction in Alaska.

Supported Data Sources:
- Sentinel-1 (SAR)
- Sentinel-2 (Optical)
- Landsat 8/9
- ERA5 Weather Data
"""

__version__ = "0.1.0"

from .sentinel import SentinelDataLoader
from .weather import WeatherDataLoader

__all__ = [
    "SentinelDataLoader",
    "WeatherDataLoader",
]
