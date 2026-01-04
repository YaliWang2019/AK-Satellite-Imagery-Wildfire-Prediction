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

**Current Status:** This project is currently in the research stage.

**Expected Outcomes:** 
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

**Source Code:** [https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction) (New Project)

**Discussion Forum:** [https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/discussions](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/discussions)

**Effort:** 350 Hours

**Difficulty Level:** Medium/Hard


# Alaska Wildfire Prediction Using Satellite Imagery

Predicting wildfire risk in Alaska using satellite imagery and weather data.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Git
- 8GB+ RAM recommended
- GPU recommended for training (but not required)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/YourUsername/AK-Satellite-Imagery-Wildfire-Prediction.git
cd AK-Satellite-Imagery-Wildfire-Prediction
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
pip install -e .  # Install in editable mode
```

4. Set up credentials (see [Data Collection Guide](docs/data_collection.md))

### Project Structure
├── config/          # Configuration files
├── data/           # Data directory (gitignored)
├── src/            # Source code
├── notebooks/      # Jupyter notebooks
├── scripts/        # CLI scripts
├── tests/          # Unit tests
└── docs/           # Documentation

## 📊 Data Sources

- **Sentinel-2**: Optical imagery (10m resolution)
- **Sentinel-1**: SAR imagery (10m resolution)
- **Landsat 8/9**: Multispectral imagery (30m resolution)
- **MODIS**: Fire detection (1km resolution)
- **Weather Data**: ERA5, NOAA

## 🔥 Usage

### Download Data
```bash
python scripts/download_data.py --satellite sentinel2 --start-date 2020-01-01 --end-date 2023-12-31
```

### Preprocess Data
```bash
python scripts/preprocess_data.py --input data/raw/ --output data/processed/
```

### Train Model
```bash
python scripts/train_model.py --config config/config.yaml
```

### Make Predictions
```bash
python scripts/predict.py --model models/best_models/cnn_lstm.pth --input data/test/
```

## 📚 Documentation

- [Installation Guide](docs/installation.md)
- [Data Collection](docs/data_collection.md)
- [Model Training](docs/model_training.md)
- [API Reference](docs/api_reference.md)

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](docs/contributing.md)

## 📝 License

Apache 2.0 - See [LICENSE](LICENSE)

## 📧 Contact

- Mentors: Yali Wang, Arghya Kusum Das
- Project: [GitHub Repository](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction)