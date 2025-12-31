# Alaska Wildfire Prediction Using Satellite Imagery

**Mentors:** Yali Wang (ywang35 -at- alaska.edu) and Arghya Kusum Das (akdas -at- alaska.edu)

## Overview
Given Alaska’s unique wildfire patterns, where large-scale fires occur annually in boreal forests, tundra, and remote wilderness, predicting fire-prone areas can help mitigate disasters and optimize resource allocation. The presence of vegetation (fuel) is necessary for a fire, but the determining factors are weather conditions (humidity, wind speed, temperature) and an ignition source (lightning, human activity, etc.).

This project aims to develop a hybrid deep learning model to predict wildfire risk in Alaska by integrating optical, thermal, and synthetic aperture radar (SAR) satellite imagery with ground-based weather data.

Traditional wildfire prediction relies on weather data, historical fire records, and human observations, which can be delayed or inaccurate in remote areas like Alaska. In contrast, satellite imagery provides real-time, high-resolution insights into vegetation health, thermal anomalies, burn severity mapping, soil moisture, fuel dryness, and even cloud-penetrating fire detection.

---

## Satellite Choices

| Satellite | Resolution | Revisit Frequency | Why Use It? |
|---------|-----------|------------------|------------|
| Landsat 8 & 9 (NASA/USGS) | 30m (multispectral), 100m (thermal) | 16 days | Tracks pre/post-fire vegetation and burn severity |
| Sentinel-2 (ESA) | 10m (RGB, NIR), 20m (SWIR) | 5 days | High-resolution fire risk classification |
| MODIS (NASA) | 250m–1km | Daily | Historical fire perimeters |
| VIIRS (NOAA) | 375m–750m | Daily | Real-time fire hotspots |
| Sentinel-1 (ESA) | 5m–20m | 6–12 days | SAR-based moisture & burn mapping |
| ALOS-2 (JAXA) | 10m–100m | 14 days | L-band SAR for dry fuel detection |

---

## Additional Ground Data Sources
1. **ERA5 Climate Reanalysis (ECMWF)** – temperature, wind, humidity  
2. **NOAA NWS Weather Data** – near real-time weather observations  
3. **Alaska Fire Service (AFS)** – historical ignition source data  

---

## Current Status
This project is currently in the **research and early development stage**.

---

## Expected Outcomes

### Minimum Viable Product (MVP)
Fire risk classification based on pre-fire satellite imagery:
- **High Fire Risk**
- **Moderate Risk**
- **No Risk**

Prediction horizons: **1 month, 3 months, 6 months**

### Key Components
1. **Data Pipeline Development**
   - Sentinel-2 preprocessing (band selection, cloud masking, cropping)
   - Sentinel-1 SAR feature extraction (vegetation density, soil moisture)
   - Weather time-series integration (ERA5 / NOAA)

2. **Model Training & Prediction**
   - Hybrid deep learning models (e.g., CNN–LSTM or alternatives)
   - Performance evaluation and risk metrics
   - Web-based GIS visualization dashboard

---

## Required Skills
- Python  
- Machine Learning / Deep Learning  
- Remote sensing & geospatial data processing  

---

## Getting Started (New Contributors)

This repository is in an early research stage.  
The instructions below provide a **minimal local setup** to explore the codebase and begin contributing.

### Prerequisites
- Python **3.9+**
- Git
- Linux / macOS / Windows
- (Optional) Jupyter Notebook

### Clone the Repository
```bash
git clone https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction.git
cd AK-Satellite-Imagery-Wildfire-Prediction

###Create a Virtual Environment (Recommended)
python3 -m venv venv
source venv/bin/activate


Ubuntu/Debian users:
If venv is missing, install it with
sudo apt install python3.x-venv


###Install Dependencies

If requirements.txt exists:
pip install -r requirements.txt


Otherwise, install minimal dependencies:
pip install numpy pandas matplotlib scikit-learn rasterio xarray netCDF4 jupyter


###Suggested Project Structure (Proposed)

AK-Satellite-Imagery-Wildfire-Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── preprocessing/
│   ├── sentinel2.py
│   └── sentinel1_sar.py
│
├── weather/
│   └── era5_loader.py
│
├── models/
│   ├── cnn.py
│   └── cnn_lstm.py
│
├── notebooks/
│
├── evaluation/
│
└── README.md


###Contribution Guidelines

Fork the repository
Create a feature branch
Make small, well-scoped changes
Submit a Pull Request with a clear description
New contributors are encouraged to start with:
Documentation improvements
Data preprocessing scripts
Exploratory analysis notebooks

###Links

Source Code: https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction

Discussion Forum: https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/discussions

Effort: 350 Hours
Difficulty Level: Medium / Hard