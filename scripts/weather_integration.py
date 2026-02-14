"""
Weather Integration Script for Alaska Wildfire Prediction
Fixed Version with Proper GeoTIFF Export
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
from datetime import datetime, timedelta


#CONFIG 

ALASKA_BBOX = [-179.0, 51.0, -129.0, 71.0]
ALASKA_STATIONS = ["PANC", "PAFA"]


#ERA5 (Synthetic Prototype)

def fetch_era5_weather_data(start_date, end_date, bbox=None):

    if bbox is None:
        bbox = ALASKA_BBOX

    dates = pd.date_range(start_date, end_date, freq="D")
    lat = np.linspace(bbox[1], bbox[3], 50)
    lon = np.linspace(bbox[0], bbox[2], 50)

    temperature = np.random.normal(10, 15, (len(dates), 50, 50))
    humidity = np.random.uniform(30, 90, (len(dates), 50, 50))
    wind_speed = np.random.exponential(5, (len(dates), 50, 50))
    precipitation = np.random.exponential(2, (len(dates), 50, 50))

    ds = xr.Dataset(
        {
            "temperature_2m": (["time", "latitude", "longitude"], temperature),
            "relative_humidity": (["time", "latitude", "longitude"], humidity),
            "wind_speed": (["time", "latitude", "longitude"], wind_speed),
            "precipitation": (["time", "latitude", "longitude"], precipitation),
        },
        coords={
            "time": dates,
            "latitude": lat,
            "longitude": lon,
        },
    )

    return ds


#FIRE WEATHER INDEX 

def create_fire_weather_index(weather_data):

    temperature = weather_data["temperature_2m"]
    humidity = weather_data["relative_humidity"]
    wind_speed = weather_data["wind_speed"]
    precipitation = weather_data["precipitation"]

    ffmc = 85 + (temperature * 0.1) - (humidity * 0.2) \
           + (wind_speed * 0.1) - (precipitation * 2)

    ffmc = np.clip(ffmc, 0, 101)

    bui = ffmc * 0.5 + np.random.normal(50, 20, ffmc.shape)

    fwi = (ffmc + bui) / 2

    fwi_ds = xr.Dataset(
        {
            "fwi": (["time", "latitude", "longitude"], fwi.values)
        },
        coords={
            "time": weather_data.time,
            "latitude": weather_data.latitude,
            "longitude": weather_data.longitude,
        },
    )

    return fwi_ds


# RISK COMPOSITE

def create_weather_fire_risk_composite(fwi_data):

    recent_fwi = fwi_data["fwi"].isel(time=-1)

    # Synthetic historical fire density
    fire_density = np.random.rand(50, 50)
    fire_density = fire_density / fire_density.max()

    risk_score = (recent_fwi.values / 100) * 0.6 + fire_density * 0.4

    risk_da = xr.DataArray(
        risk_score,
        dims=["latitude", "longitude"],
        coords={
            "latitude": recent_fwi.latitude,
            "longitude": recent_fwi.longitude,
        },
        name="risk_composite"
    )

    # Important for GeoTIFF
    risk_da = risk_da.rio.set_spatial_dims(
        x_dim="longitude",
        y_dim="latitude"
    )

    risk_da = risk_da.rio.write_crs("EPSG:4326")

    return risk_da


#INTEGRATION PIPELINE

def integrate_weather_fire_data(output_dir="data/weather"):

    os.makedirs(output_dir, exist_ok=True)

    print("Fetching ERA5 synthetic data...")
    era5 = fetch_era5_weather_data("2020-01-01", "2024-12-31")

    print("Creating FWI...")
    fwi = create_fire_weather_index(era5)

    print("Creating risk composite...")
    risk = create_weather_fire_risk_composite(fwi)

    # Save NetCDF
    era5_path = os.path.join(output_dir, "era5_weather.nc")
    era5.to_netcdf(era5_path)

    fwi_path = os.path.join(output_dir, "fire_weather_index.nc")
    fwi.to_netcdf(fwi_path)

    # Save GeoTIFF
    risk_path = os.path.join(output_dir, "weather_fire_risk.tif")
    risk.rio.to_raster(risk_path, dtype="float32")

    print("Files generated:")
    print(era5_path)
    print(fwi_path)
    print(risk_path)

    return {
        "era5": era5_path,
        "fwi": fwi_path,
        "risk": risk_path
    }


#MAIN

if __name__ == "__main__":

    integrated = integrate_weather_fire_data()

    print("\nWeather integration complete!")
