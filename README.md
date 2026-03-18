# Alaska Wildfire Prediction Using Satellite Imagery

**Mentors:** Yali Wang (ywang35 -at- alaska.edu) and Arghya Kusum Das (akdas -at- alaska.edu)

**Overview:** Given Alaska’s unique wildfire patterns, where large-scale fires occur annually in boreal forests, tundra, and remote wilderness, predicting fire-prone areas can help mitigate disasters and optimize resource allocation. The presence of vegetation (fuel) is necessary for a fire, but the determining factors are weather conditions (humidity, wind speed, temperature) and an ignition source (lightning, human activity, etc.). 
This project aims to develop a hybrid deep learning model to predict wildfire risk in Alaska by integrating optical, thermal, and synthetic aperture radar (SAR) satellite imagery with ground-based weather data.
Traditional wildfire prediction relies on weather data, historical fire records, and human observations, which can be delayed or inaccurate in remote areas like Alaska. In contrast, satellite imagery provides real-time, high-resolution insights into vegetation health, thermal anomalies, burn severity mapping, soil moisture, fuel dryness, and even cloud-penetrating fire detection.

Satellite choices:

| Satellite | Resolution | Revisit Frequency | Why Use It? |
| ------ | ------ | ------ | ------ |
| Landsat 8 & 9 (NASA/USGS) | 30m (multispectral), 100m (thermal) | 16 days | Tracks pre/post-fire vegetation and burn severity with great detail.|
| Sentinel-2 (ESA) | 10m (RGB, NIR), 20m (SWIR) | 5 days | High-resolution images for fire risk classification and early warnings. |
| MODIS (Terra/Aqua, NASA) | 250m (fire detection), 1km (thermal) | Daily | Provides historical fire perimeters and active fire locations. |
| VIIRS (Suomi NPP & NOAA-20) | 375m (fire detection), 750m (thermal) | Daily | Real-time fire monitoring, capturing active hotspots. |
| Sentinel-1 (ESA) | 5m - 20m | 6-12 days | SAR imaging for vegetation moisture & burned area mapping. |
| ALOS-2 (JAXA) | 10m - 100m | 14 days | L-band SAR for detecting dry fuel and terrain changes. |

Additional ground data sources:

1). ERA5 Climate Reanalysis (ECMWF): Provides historical & real-time temperature, wind, and humidity data.

2). NOAA NWS Weather Data: Near real-time humidity, wind, and temperature.

3). Alaska Fire Service (AFS) Wildfire Data: Historical ignition source data (lightning, human activity).

## Project Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Alaska Wildfire Prediction               │
└─────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │    │  Preprocessing  │    │  ML Pipeline    │
│                 │    │                 │    │                 │
│ • Sentinel-1/2  │───▶│ • Cloud Removal │───▶│ • CNN-LSTM      │
│ • Landsat 8/9   │    │ • Band Selection│    │ • Feature Eng   │
│ • MODIS/VIIRS   │    │ • CRS Transform │    │ • Risk Classify │
│ • ERA5 Weather  │    │ • Time Alignment│    │ • Validation    │
│ • AFS Fire Data │    │ • SAR Analysis  │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                    ┌─────────────────┐    ┌─────────────────┐
                    │  Data Storage   │    │  Visualization  │
                    │                 │    │                 │
                    │ • Raw Data      │    │ • GIS Dashboard │
                    │ • Processed     │    │ • Risk Maps     │
                    │ • Features      │    │ • Time Series   │
                    │ • Models        │    │ • Reports       │
                    └─────────────────┘    └─────────────────┘
```

## Project Structure

```
AK-Satellite-Imagery-Wildfire-Prediction/
├── data/
│   ├── raw/                 # Original satellite and weather data
│   ├── processed/           # Cleaned and preprocessed datasets
│   └── features/            # Extracted features for ML models
├── docs/
│   ├── setup.md            # Development environment setup
│   ├── data_sources.md     # Data acquisition and formats
│   └── preprocessing.md    # Data processing pipeline
├── notebooks/
│   ├── exploration/        # Data exploration and analysis
│   ├── preprocessing/      # Data cleaning and feature engineering
│   └── modeling/           # Model development and evaluation
├── src/
│   ├── data/              # Data loading and preprocessing modules
│   ├── features/          # Feature engineering utilities
│   ├── models/            # ML model implementations
│   ├── visualization/     # Plotting and dashboard utilities
│   └── utils/             # Common utility functions
├── models/                # Trained model artifacts
├── logs/                  # Training and processing logs
├── tests/                 # Unit and integration tests
├── requirements.txt       # Python dependencies
├── .env.example          # Environment configuration template
├── CONTRIBUTING.md       # Contribution guidelines
└── README.md             # Project overview and documentation
```

## Project Status

**Current Phase:** Research and Development

**Completed:**
- Project setup and documentation framework
- Development environment configuration
- Data source identification and API access planning

**In Progress:**
- Data acquisition pipeline development
- Preprocessing workflow design
- Baseline model architecture research

**Upcoming:**
- Sentinel-1/2 data preprocessing implementation
- Weather data integration pipeline
- CNN-LSTM model development
- Risk classification system
- Web-based GIS dashboard

**Timeline:** 350 hours over GSoC 2024 period
**Difficulty:** Medium/Hard
**Contributors:** Open for GSoC participants and community contributors

## Expected Outcomes 
This project aims to develop a deep-learning model that predicts wildfire risk in Alaska using a combination of satellite and ground-based weather data. The expected outcome of this project would involve both the dataset preprocessing pipeline and the performance of the developed model. Especially, the dataset preprocessing would include how to process the pre-fire and post-fire images efficiently and integrate the ground-based data with satellite imagery. Expected outcomes include:

Minimum viable product (MVP): 

Fire risk classification: Given pre-fire satellite images, the model predicts the probability of a fire occurring within a defined time frame like 1 month, 3 months, or 6 months. The classifications should be "High Fire Risk," "Moderate Risk," or "No Risk."

1). Data pipeline development:

Preprocessing satellite images: Band selection, geospatial cropping, cloud removal (For this step, we are mostly interested in analyzing [Sentinel-2 data](https://dataspace.copernicus.eu/explore-data/data-collections/sentinel-data/sentinel-2));

Synthetic Aperture Radar (SAR) analysis: Extracting fuel moisture & terrain features (For this step, we are mostly interested in extracting information like vegetation density and soil moisture from [Sentinel-1 SAR data](https://dataspace.copernicus.eu/explore-data/data-collections/sentinel-data/sentinel-1));

Time-series weather data integration: Incorporating temperature, wind, and humidity. We have access to past decades of weather data for almost the past 30 years for multiple different places in Alaska.

2). Model training and prediction:

A hybrid model such as CNN-LSTM that analyzes satellite data and time-series weather trends (CNN-LSTM is just an example. We are open to multiple different types of analysis methodology);

A web-based GIS dashboard to visualize fire-prone regions in Alaska;

A report on model performance and fire risk metrics.

**Required Skills:** Python. Experience with deep learning and machine learning.

**Code Challenge:** Experience with multi-band satellite imagery, geospatial data processing (like ArcGIS Pro), and remote sensing.

## Resources

- **Source Code:** [GitHub Repository](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction)
- **Discussion Forum:** [GitHub Discussions](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/discussions)
- **Setup Guide:** [docs/setup.md](docs/setup.md)
- **Configuration Guide:** [docs/configuration.md](docs/configuration.md)
- **Logging Guide:** [docs/logging.md](docs/logging.md)

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for detailed instructions on how to get started.

**Quick Links:**
- [Setup Guide](docs/setup.md) - Development environment setup
- [Configuration Guide](docs/configuration.md) - Project paths, API keys, and settings
- [Logging & Error Handling](docs/logging.md) - Debug and error management best practices
- [Example Notebook](notebooks/01_data_exploration.ipynb) - Getting started with satellite data and vegetation indices
- [Discussions](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/discussions) - Ask questions and share ideas
- [Issues](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/issues) - Report bugs or request features

## Features Implemented

**Vegetation Indices Module** ([src/features](src/features))
- NDVI (Normalized Difference Vegetation Index) - vegetation health
- NBR (Normalized Burn Ratio) - burn severity detection
- NDWI (Normalized Difference Water Index) - vegetation moisture content

See [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) for a walkthrough example.

**Effort:** 350 Hours

**Difficulty Level:** Medium/Hard
