"""Constants used throughout the project."""

from enum import Enum


class SatelliteType(Enum):
    """Supported satellite types."""
    SENTINEL1 = "sentinel1"
    SENTINEL2 = "sentinel2"
    LANDSAT = "landsat"
    MODIS = "modis"


class RiskLevel(Enum):
    """Fire risk levels."""
    HIGH = "High Risk"
    MODERATE = "Moderate Risk"
    LOW = "No Risk"


# Sentinel-2 Band Names
SENTINEL2_BANDS = {
    "B01": "Coastal aerosol",
    "B02": "Blue",
    "B03": "Green",
    "B04": "Red",
    "B05": "Red Edge 1",
    "B06": "Red Edge 2",
    "B07": "Red Edge 3",
    "B08": "NIR",
    "B08A": "NIR narrow",
    "B09": "Water vapour",
    "B10": "SWIR - Cirrus",
    "B11": "SWIR 1",
    "B12": "SWIR 2"
}

# Landsat Band Names
LANDSAT_BANDS = {
    "SR_B1": "Coastal/Aerosol",
    "SR_B2": "Blue",
    "SR_B3": "Green",
    "SR_B4": "Red",
    "SR_B5": "NIR",
    "SR_B6": "SWIR 1",
    "SR_B7": "SWIR 2"
}

# Alaska Bounding Box [min_lon, min_lat, max_lon, max_lat]
ALASKA_BBOX = (-170.0, 51.0, -130.0, 72.0)

# Fire season months (typically May-September in Alaska)
FIRE_SEASON_MONTHS = [5, 6, 7, 8, 9]