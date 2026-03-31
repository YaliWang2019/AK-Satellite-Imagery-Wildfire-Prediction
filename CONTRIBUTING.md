# Contributing to AK Wildfire Prediction

Thank you for your interest in contributing! This guide will help you set up
the project locally and run the wildfire risk dashboard.

---

## Prerequisites

- Python 3.10 or higher
- Git
- A GitHub account (to fork and submit PRs)

---

## 1. Fork & Clone

```bash
# Fork via GitHub UI, then:
git clone https://github.com/<YOUR_USERNAME>/AK-Satellite-Imagery-Wildfire-Prediction.git
cd AK-Satellite-Imagery-Wildfire-Prediction
```

---

## 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `geopandas` and `rasterio` may require additional system
> libraries. See platform-specific installation notes:
> - **Windows:** `pip install rasterio` from [Christoph Gohlke's wheels](https://www.lfd.uci.edu/~gohlke/pythonlibs/)
> - **Linux:** `sudo apt-get install libgdal-dev`
> - **macOS:** `brew install gdal`

---

## 4. Run the GIS Dashboard

The dashboard works **without** real satellite data — it uses synthetic
demo data so you can explore it immediately:

```bash
streamlit run dashboard/app.py
```

This opens the wildfire risk map in your browser at `http://localhost:8501`.

### Dashboard Features
- **Interactive map** of Alaska with color-coded fire risk per community
- **Date slider** to step through bi-weekly predictions
- **Risk filter** checkboxes (High / Moderate / Low)
- **Data table** with sortable community-level stats
- **Trend chart** showing risk evolution over time
- **CSV export** for any date snapshot

---

## 5. Project Structure

```
AK-Satellite-Imagery-Wildfire-Prediction/
├── dashboard/
│   ├── app.py                  # Main Streamlit dashboard
│   └── data/                   # Model prediction outputs (CSV)
├── data/                       # (future) Satellite data ingestion
│   └── sentinel2/              # Sentinel-2 preprocessing modules
├── weather/                    # (future) ERA5 / NOAA data fetchers
├── models/                     # (future) CNN-LSTM model definitions
├── requirements.txt            # Python dependencies
├── CONTRIBUTING.md             # This file
└── README.md                   # Project overview
```

---

## 6. Connecting Real Model Output to the Dashboard

When the CNN-LSTM model produces predictions, save them as a CSV at:

```
dashboard/data/sample_predictions.csv
```

With the following columns:

| Column       | Type   | Description                          |
|--------------|--------|--------------------------------------|
| `community`  | str    | Location name                        |
| `lat`        | float  | Latitude                             |
| `lon`        | float  | Longitude                            |
| `date`       | str    | ISO date string (`YYYY-MM-DD`)       |
| `risk_score` | float  | Model output probability (0.0–1.0)   |
| `risk_label` | str    | `High` / `Moderate` / `Low`          |
| `ndvi`       | float  | Normalized Difference Vegetation Index |
| `temperature`| float  | Temperature in °C                    |
| `humidity`   | float  | Relative humidity (%)                |
| `wind_speed` | float  | Wind speed (km/h)                    |

The dashboard will automatically load this file instead of synthetic data.

---

## 7. Submitting a Pull Request

1. Create a new branch: `git checkout -b feat/your-feature-name`
2. Make your changes with clear, documented code
3. Run any tests: `pytest`
4. Push and open a PR against `YaliWang2019:main`
5. Describe **what** you changed and **why** in the PR description

---

## 8. Communication

- **GitHub Discussions:** https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction/discussions
- Please be respectful and patient — mentors are reviewing many proposals

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
