"""
Main Pipeline Script for Alaska Wildfire Prediction

This script orchestrates the entire workflow:
1. Data retrieval
2. Cloud filtering
3. NDVI calculation
4. Scaling and calibration
5. Spatial composites
6. CNN training prototype
7. SAR processing
8. Weather integration
9. GIS dashboard
"""

import os
import subprocess
import sys

def run_script(script_name, *args):
    """
    Run a Python script with arguments.

    Args:
        script_name (str): Name of the script to run
        *args: Arguments to pass to the script
    """
    script_path = os.path.join("scripts", script_name)
    cmd = [sys.executable, script_path] + list(args)

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"✓ {script_name} completed successfully")
        print(result.stdout)
    else:
        print(f"✗ {script_name} failed")
        print(result.stderr)
        sys.exit(1)

def setup_directories():
    """Create necessary directories."""
    directories = [
        "data/sentinel2",
        "data/processed",
        "data/composites",
        "data/tiles/images",
        "data/tiles/labels",
        "data/models",
        "data/weather",
        "notebooks"
    ]

    for dir_path in directories:
        os.makedirs(dir_path, exist_ok=True)
        print(f"Created directory: {dir_path}")

def main():
    """Run the complete pipeline."""
    print("Starting Alaska Wildfire Prediction Pipeline")
    print("=" * 50)

    # Setup directories
    setup_directories()

    # Step 1: Data Retrieval
    print("\nStep 1: Data Retrieval")
    run_script("data_retrieval.py")

    # Step 2: Scaling and Calibration
    print("\nStep 2: Scaling and Calibration")
    run_script("scaling_calibration.py")

    # Step 3: Cloud Filtering
    print("\nStep 3: Cloud Filtering")
    run_script("cloud_filtering.py")

    # Step 4: NDVI Calculation
    print("\nStep 4: NDVI Calculation")
    run_script("ndvi_calculation.py")

    # Step 5: Spatial Composites
    print("\nStep 5: Spatial Composites")
    run_script("spatial_composites.py")

    # Step 6: CNN Training Prototype
    print("\nStep 6: CNN Training Prototype")
    run_script("cnn_training.py")

    # Step 7: SAR Processing
    print("\nStep 7: SAR Processing")
    run_script("sar_processing.py")

    # Step 8: Weather Integration
    print("\nStep 8: Weather Integration")
    run_script("weather_integration.py")

    # Step 9: GIS Dashboard
    print("\nStep 9: GIS Dashboard")
    run_script("gis_dashboard.py")

    print("\n" + "=" * 50)
    print("Enhanced Pipeline completed successfully!")
    print("\nNext steps:")
    print("- Review processed data in data/processed/")
    print("- Check composites in data/composites/")
    print("- View GIS dashboard: gis_dashboard.html")
    print("- View CNN results: data/models/fire_cnn.pth")
    print("- Initialize DVC for data versioning")
    print("- Deploy model for real-time predictions")

if __name__ == "__main__":
    main()
