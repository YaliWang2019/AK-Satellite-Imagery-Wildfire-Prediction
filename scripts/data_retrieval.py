"""
Data Retrieval Script for Sentinel-2 L2A Surface Reflectance

This script queries Sentinel-2 L2A data via STAC API or SentinelHub APIs,
targeting Alaska tiles and dates of interest.
"""

import os
import argparse
from pystac_client import Client
from sentinelsat import SentinelAPI, read_geojson, geojson_to_wkt
import geopandas as gpd
from shapely.geometry import box
import json


STAC_URL = "https://earth-search.aws.element84.com/v1"  
SENTINEL_API_URL = "https://apihub.copernicus.eu/apihub"
USERNAME = os.getenv("SENTINEL_USERNAME")  # Set environment variable
PASSWORD = os.getenv("SENTINEL_PASSWORD")  # Set environment variable

# Alaska regions with bounding boxes 
ALASKA_REGIONS = {
    "Alaska": [-179.0, 51.0, -129.0, 71.0],  # Full state
    "Interior Alaska": [-160.0, 61.0, -140.0, 68.0],  
    "Southcentral Alaska": [-155.0, 59.0, -145.0, 63.0],  
    "Southeast Alaska": [-140.0, 54.0, -130.0, 60.0],  
    "Arctic Alaska": [-170.0, 68.0, -140.0, 71.0], 
}


START_DATE = "2024-06-01"
END_DATE = "2024-09-30"


MAX_CLOUD_COVER = 20

def query_stac_api(bbox, start_date, end_date, max_cloud_cover=20):
    """
    Query Sentinel-2 L2A data using STAC API.

    Args:
        bbox (list): Bounding box [min_lon, min_lat, max_lon, max_lat]
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        max_cloud_cover (int): Maximum cloud cover percentage

    Returns:
        list: List of STAC items
    """
    client = Client.open(STAC_URL)

    search = client.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
        limit=100
    )

    items = list(search.items())
    print(f"Found {len(items)} Sentinel-2 L2A items")
    return items

def query_sentinelsat_api(bbox, start_date, end_date, max_cloud_cover=20):
    """
    Query Sentinel-2 L2A data using SentinelSat API.

    Args:
        bbox (list): Bounding box [min_lon, min_lat, max_lon, max_lat]
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        max_cloud_cover (int): Maximum cloud cover percentage

    Returns:
        dict: Search results
    """
    if not USERNAME or not PASSWORD:
        raise ValueError("Sentinel username and password must be set as environment variables")

    api = SentinelAPI(USERNAME, PASSWORD, SENTINEL_API_URL)

    footprint = geojson_to_wkt(box(*bbox).__geo_interface__)

    products = api.query(
        footprint,
        date=(start_date, end_date),
        platformname='Sentinel-2',
        processinglevel='Level-2A',
        cloudcoverpercentage=(0, max_cloud_cover)
    )

    print(f"Found {len(products)} Sentinel-2 L2A products")
    return products

def download_data(products, download_dir="data/sentinel2"):
    """
    Download selected products.

    Args:
        products (dict): Products to download
        download_dir (str): Directory to save downloads
    """
    os.makedirs(download_dir, exist_ok=True)

    
    if products:
        product_id = list(products.keys())[0]
        api.download(product_id, directory_path=download_dir)
        print(f"Downloaded product: {product_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieve Sentinel-2 data for Alaska wildfire prediction")
    parser.add_argument("--region", type=str, default="Alaska", choices=ALASKA_REGIONS.keys(),
                        help="Alaska region to query (default: Alaska)")
    parser.add_argument("--start-date", type=str, default=START_DATE,
                        help="Start date in YYYY-MM-DD format")
    parser.add_argument("--end-date", type=str, default=END_DATE,
                        help="End date in YYYY-MM-DD format")
    parser.add_argument("--max-cloud", type=int, default=MAX_CLOUD_COVER,
                        help="Maximum cloud cover percentage")

    args = parser.parse_args()

    # Select bounding box based on region
    bbox = ALASKA_REGIONS[args.region]
    print(f"Selected region: {args.region}")
    print(f"Bounding box: {bbox}")

    try:
        
        print("Querying STAC API for Sentinel-2 data...")
        items = query_stac_api(bbox, args.start_date, args.end_date, args.max_cloud)

        
        metadata = []
        for item in items:
            metadata.append({
                "id": item.id,
                "datetime": item.datetime.isoformat(),
                "bbox": item.bbox,
                "cloud_cover": item.properties.get("eo:cloud_cover"),
                "assets": list(item.assets.keys())
            })

        with open("data/sentinel2_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        print("Metadata saved to data/sentinel2_metadata.json")

    except Exception as e:
        print(f"STAC API query failed: {e}")
        print("Creating dummy metadata for prototype...")
        
        metadata = [
            {
                "id": f"S2B_MSIL2A_{args.start_date.replace('-', '')}T000000_N0511_R000_T00WNQ_{args.start_date.replace('-', '')}T000000",
                "datetime": f"{args.start_date}T00:00:00Z",
                "bbox": bbox,
                "cloud_cover": 5.0,
                "assets": ["B02", "B03", "B04", "B08", "B11", "B12"]
            }
        ]
        with open("data/sentinel2_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        print("Dummy metadata saved to data/sentinel2_metadata.json")


    
