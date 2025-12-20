# Data Sources and Formats

This document provides detailed information about the datasets used in the Alaska Wildfire Prediction project, including satellite imagery, weather data, and fire records.

## Satellite Data Sources

### Sentinel-1 (SAR Data)
**Provider:** European Space Agency (ESA)  
**Access:** [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/)

**Technical Specifications:**
- **Sensor Type:** C-band Synthetic Aperture Radar (SAR)
- **Spatial Resolution:** 5m - 20m (depending on acquisition mode)
- **Temporal Resolution:** 6-12 days (depending on location)
- **Polarization:** VV, VH, HH, HV
- **Acquisition Modes:** 
  - Interferometric Wide Swath (IW): 250km swath, 5x20m resolution
  - Extra Wide Swath (EW): 400km swath, 20x40m resolution

**Data Format:**
- **File Format:** SAFE (Standard Archive Format for Europe)
- **Data Type:** Complex (SLC) or Ground Range Detected (GRD)
- **Coordinate System:** WGS84 (EPSG:4326)
- **File Size:** ~1-8 GB per scene

**Use Cases for Wildfire Prediction:**
- Vegetation moisture content estimation
- Burned area mapping and severity assessment
- Fuel load estimation through backscatter analysis
- All-weather monitoring (cloud penetration capability)

### Sentinel-2 (Optical Data)
**Provider:** European Space Agency (ESA)  
**Access:** [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/)

**Technical Specifications:**
- **Sensor Type:** Multi-Spectral Instrument (MSI)
- **Spatial Resolution:** 
  - 10m: Blue (B2), Green (B3), Red (B4), NIR (B8)
  - 20m: Red Edge (B5,B6,B7), NIR (B8A), SWIR (B11,B12)
  - 60m: Coastal (B1), Water Vapor (B9), Cirrus (B10)
- **Temporal Resolution:** 5 days (with twin satellites)
- **Swath Width:** 290 km

**Data Format:**
- **File Format:** SAFE format with JP2 compressed bands
- **Data Type:** Level-1C (Top of Atmosphere) or Level-2A (Bottom of Atmosphere)
- **Coordinate System:** UTM projection (various zones for Alaska)
- **File Size:** ~1 GB per scene (Level-1C)

**Key Bands for Fire Analysis:**
- **B4 (Red, 665nm):** Vegetation health, burn scars
- **B8 (NIR, 842nm):** Vegetation vigor, water content
- **B11 (SWIR, 1610nm):** Fire detection, burn severity
- **B12 (SWIR, 2190nm):** Fire detection, soil moisture

**Vegetation Indices:**
- **NDVI:** (B8-B4)/(B8+B4) - Vegetation health
- **NBR:** (B8-B12)/(B8+B12) - Burn severity
- **NDWI:** (B3-B8)/(B3+B8) - Water content

### Landsat 8 & 9
**Provider:** NASA/USGS  
**Access:** [EarthExplorer](https://earthexplorer.usgs.gov/) or Google Earth Engine

**Technical Specifications:**
- **Spatial Resolution:** 30m (multispectral), 100m (thermal)
- **Temporal Resolution:** 16 days
- **Spectral Bands:** 11 bands (Landsat 8), 11 bands (Landsat 9)

**Data Format:**
- **File Format:** GeoTIFF
- **Coordinate System:** UTM (Alaska: Zones 3-8)
- **Data Type:** Level-1 or Level-2 surface reflectance

### MODIS & VIIRS
**Provider:** NASA  
**Access:** [NASA Earthdata](https://earthdata.nasa.gov/)

**Technical Specifications:**
- **MODIS:** 250m-1km resolution, daily coverage
- **VIIRS:** 375m-750m resolution, daily coverage

**Fire Products:**
- **MOD14/MYD14:** Active fire locations
- **MCD64A1:** Burned area monthly product
- **VNP14:** VIIRS active fire product

## Weather Data Sources

### ERA5 Climate Reanalysis
**Provider:** European Centre for Medium-Range Weather Forecasts (ECMWF)  
**Access:** [Climate Data Store](https://cds.climate.copernicus.eu/)

**Technical Specifications:**
- **Spatial Resolution:** 0.25° × 0.25° (~31 km)
- **Temporal Resolution:** Hourly
- **Temporal Coverage:** 1940-present (3-month delay)
- **Variables Available:**
  - 2m temperature
  - 2m dewpoint temperature
  - 10m wind speed and direction
  - Total precipitation
  - Relative humidity
  - Surface pressure
  - Soil moisture (4 levels)

**Data Format:**
- **File Format:** NetCDF4 or GRIB
- **Coordinate System:** WGS84 (EPSG:4326)
- **API Access:** CDS API with Python client

**Alaska-Specific Considerations:**
- High latitude accuracy validated
- Suitable for fire weather indices (FWI, FFMC, DMC, DC)
- Covers entire Alaska domain

### NOAA Weather Data
**Provider:** National Oceanic and Atmospheric Administration  
**Access:** [NOAA National Weather Service](https://www.weather.gov/)

**Data Types:**
- **METAR:** Airport weather observations
- **ASOS/AWOS:** Automated weather stations
- **RAWS:** Remote Automated Weather Stations (fire-specific)

**Variables:**
- Temperature, humidity, wind speed/direction
- Precipitation, visibility
- Fire weather indices

## Fire Data Sources

### Alaska Fire Service (AFS)
**Provider:** Alaska Interagency Coordination Center  
**Access:** [Alaska Fire Service](https://fire.ak.blm.gov/)

**Data Products:**
- **Fire Perimeters:** Historical fire boundaries (1940-present)
- **Fire Points:** Ignition locations with cause attribution
- **Fire Weather:** Weather station data from fire-prone areas

**Data Format:**
- **File Format:** Shapefile, KML, GeoJSON
- **Coordinate System:** Alaska Albers (EPSG:3338)
- **Attributes:** Fire ID, year, cause, size, suppression cost

**Fire Cause Categories:**
- Lightning
- Human (campfire, debris burning, equipment)
- Unknown

## Coordinate Reference Systems

### Primary CRS for Alaska
- **Alaska Albers Equal Area Conic (EPSG:3338)**
  - Optimized for Alaska's geography
  - Preserves area measurements
  - Recommended for analysis and modeling

### UTM Zones for Alaska
- **Zone 3 (EPSG:32603):** Western Alaska
- **Zone 4 (EPSG:32604):** West-central Alaska  
- **Zone 5 (EPSG:32605):** Central Alaska
- **Zone 6 (EPSG:32606):** East-central Alaska
- **Zone 7 (EPSG:32607):** Eastern Alaska
- **Zone 8 (EPSG:32608):** Southeastern Alaska

## Data Processing Considerations

### Temporal Alignment
- Satellite data: Match acquisition dates within ±3 days
- Weather data: Daily/hourly aggregation to match satellite temporal resolution
- Fire data: Use fire start date for pre-fire conditions

### Spatial Resampling
- Resample all data to common 30m grid (Landsat resolution)
- Use Alaska Albers projection for consistent area calculations
- Apply appropriate resampling methods (bilinear for continuous, nearest for categorical)

### Cloud Masking
- Sentinel-2: Use Scene Classification Layer (SCL)
- Landsat: Use Quality Assessment (QA) bands
- MODIS: Use state flags and quality indicators

### Data Volume Estimates
- **Sentinel-1:** ~50 GB/year for Alaska
- **Sentinel-2:** ~200 GB/year for Alaska (cloud-free scenes)
- **ERA5:** ~10 GB/year for Alaska domain
- **Fire data:** <1 GB total historical archive

## API Access Examples

### Copernicus Data Space
```python
from sentinelsat import SentinelAPI

api = SentinelAPI(username, password, 'https://catalogue.dataspace.copernicus.eu/odata/v1')
products = api.query(area=alaska_polygon, 
                    date=('20230601', '20230831'),
                    platformname='Sentinel-2')
```

### ERA5 Climate Data Store
```python
import cdsapi

c = cdsapi.Client()
c.retrieve('reanalysis-era5-single-levels',
          {'variable': ['2m_temperature', '10m_wind_speed'],
           'year': '2023', 'month': '06',
           'area': [71, -179, 54, -129]})  # Alaska bounds
```

## Quality Control

### Data Validation Checks
- Coordinate system verification
- Temporal consistency validation
- Spatial extent verification
- Missing data identification
- Outlier detection for weather variables

### Recommended Filters
- **Cloud cover:** <20% for optical imagery
- **Acquisition angle:** <30° for SAR data
- **Weather data:** Remove stations with >10% missing data
- **Fire data:** Exclude fires <1 hectare for modeling

This documentation provides the foundation for data acquisition and preprocessing workflows in the Alaska Wildfire Prediction system.