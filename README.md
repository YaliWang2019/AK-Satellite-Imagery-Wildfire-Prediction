# Wildfire Risk Prediction Pipeline

This repository contains a preliminary pipeline for constructing a wildfire dataset and training a baseline model using satellite imagery. It is part of a GSoC proposal focused on **spatiotemporal wildfire risk prediction**.

---

## Data Extraction

For each wildfire event `(lat, lon, t_event)`, we extract satellite imagery representing **pre-fire conditions only**:

- Temporal window: `[t_event - Δt, t_event - 1 day]` (no leakage)
- Spatial region: bounding box around the event
- Data source: Sentinel-2 Level-2A (Microsoft Planetary Computer)
- Bands: B04 (Red), B08 (NIR)
- Cloud cover: < 20%
- Images sorted by time, keeping the most recent `N`

---

## Dataset Construction

### Pipeline

- Extract wildfire events from VIIRS (lat, lon, date)
- Filter Sentinel-2 images **before ignition**
- Align coordinates to image pixels
- Extract fixed-size patches centered on events
- Compute **NDVI** for each patch
- Build an indexed dataset (events, images, timestamps)

### Labeling

- **Fire samples:** patches centered on wildfire locations  
- **Non-fire samples:** random locations away from fires  
- Balanced dataset with consistent patch sizes  

---

## Baseline Model

- **Model:** Lightweight CNN (3 conv layers + FC)
- **Input:** NDVI patches
- **Objective:** Predict wildfire probability within 30 days
- **Loss:** Binary cross-entropy

### Risk Levels

- Low Risk  
- Moderate Risk  
- High Risk  

### Evaluation

- 80/20 split *(to be replaced with spatial split)*
- Metrics: **F1-score, PR-AUC**

**Result:** Model outperforms random and majority baselines, showing NDVI has predictive value.

---

## Next Steps

- Spatial cross-validation  
- Temporal modeling (time series)  
- Add weather and multi-band features  
- Explore ConvLSTM / Transformer models  