"""
GIS Dashboard for Alaska Wildfire Prediction

This script creates an interactive web-based GIS dashboard for visualizing
fire risk predictions and historical fire data.
"""

import os
import folium
import pandas as pd
import numpy as np
import json
from pathlib import Path
import branca.colormap as cm
from folium.plugins import HeatMap, MarkerCluster
import webbrowser

def create_fire_risk_map(predictions_df, historical_fires_df, output_path="dashboard.html"):
    """
    Create an interactive GIS dashboard showing fire risk predictions.

    Args:
        predictions_df (pd.DataFrame): Fire risk predictions with lat/lon
        historical_fires_df (pd.DataFrame): Historical fire data
        output_path (str): Output HTML file path
    """
    # Create base map centered on Alaska
    alaska_center = [64.0, -150.0]
    m = folium.Map(location=alaska_center, zoom_start=5,
                   tiles='OpenStreetMap', control_scale=True)

    # Add satellite imagery layer
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri',
        name='Satellite',
        overlay=False,
        control=True
    ).add_to(m)

    # Create risk level colormap
    risk_colors = {
        'High Risk': '#ff0000',
        'Moderate Risk': '#ffa500',
        'Low Risk': '#ffff00',
        'No Risk': '#00ff00'
    }

    # Add prediction markers
    marker_cluster = MarkerCluster(name='Fire Risk Predictions').add_to(m)

    for _, row in predictions_df.iterrows():
        risk_level = row['risk_level']
        color = risk_colors.get(risk_level, '#808080')

        popup_content = f"""
        <div style="width: 200px;">
            <h4>Fire Risk Prediction</h4>
            <p><b>Risk Level:</b> {risk_level}</p>
            <p><b>Probability:</b> {row.get('probability', 'N/A'):.2%}</p>
            <p><b>Location:</b> {row['latitude']:.4f}, {row['longitude']:.4f}</p>
            <p><b>Date:</b> {row.get('date', 'Current')}</p>
        </div>
        """

        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            popup=folium.Popup(popup_content, max_width=300),
        ).add_to(marker_cluster)

    # Add historical fires as heatmap
    if not historical_fires_df.empty:
        heat_data = []
        for _, fire in historical_fires_df.iterrows():
            # Weight by fire size
            weight = min(fire.get('size_acres', 100) / 1000, 1.0)
            heat_data.append([fire['latitude'], fire['longitude'], weight])

        HeatMap(heat_data, name='Historical Fires', radius=15, blur=10).add_to(m)

    # Add historical fire markers
    fire_cluster = MarkerCluster(name='Historical Fire Incidents').add_to(m)

    for _, fire in historical_fires_df.iterrows():
        popup_content = f"""
        <div style="width: 250px;">
            <h4>Historical Fire</h4>
            <p><b>Fire ID:</b> {fire['fire_id']}</p>
            <p><b>Year:</b> {fire['year']}</p>
            <p><b>Size:</b> {fire.get('size_acres', 'Unknown')} acres</p>
            <p><b>Cause:</b> {fire.get('cause', 'Unknown')}</p>
            <p><b>Discovery:</b> {fire.get('discovery_date', 'Unknown')}</p>
        </div>
        """

        folium.CircleMarker(
            location=[fire['latitude'], fire['longitude']],
            radius=6,
            color='red',
            fill=True,
            fill_color='red',
            fill_opacity=0.6,
            popup=folium.Popup(popup_content, max_width=300),
        ).add_to(fire_cluster)

    # Add legend
    legend_html = '''
    <div style="position: fixed;
                bottom: 50px; left: 50px; width: 180px; height: 120px;
                background-color: white; border:2px solid grey; z-index:9999;
                font-size:14px; padding: 10px">
    <p><b>Fire Risk Legend</b></p>
    <p><span style="color:red;">●</span> High Risk</p>
    <p><span style="color:orange;">●</span> Moderate Risk</p>
    <p><span style="color:yellow;">●</span> Low Risk</p>
    <p><span style="color:green;">●</span> No Risk</p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))

    # Add layer control
    folium.LayerControl().add_to(m)

    # Add fullscreen button
    from folium.plugins import Fullscreen
    Fullscreen().add_to(m)

    # Save map
    m.save(output_path)
    print(f"GIS dashboard saved to: {output_path}")

    return m

def create_predictions_dataframe(num_predictions=500):
    """
    Create synthetic prediction data for demonstration.

    Args:
        num_predictions (int): Number of prediction points

    Returns:
        pd.DataFrame: Prediction data
    """
    # Alaska bounding box
    min_lat, max_lat = 60.0, 68.0
    min_lon, max_lon = -165.0, -130.0

    predictions = []

    for i in range(num_predictions):
        
        lat = np.random.uniform(min_lat, max_lat)
        lon = np.random.uniform(min_lon, max_lon)

        
        base_risk = (lat - min_lat) / (max_lat - min_lat) * 0.6
        base_risk += (lon - min_lon) / (max_lon - min_lon) * 0.4

        
        risk_score = base_risk + np.random.normal(0, 0.2)
        risk_score = np.clip(risk_score, 0, 1)

        
        if risk_score > 0.7:
            risk_level = 'High Risk'
        elif risk_score > 0.4:
            risk_level = 'Moderate Risk'
        elif risk_score > 0.2:
            risk_level = 'Low Risk'
        else:
            risk_level = 'No Risk'

        prediction = {
            'latitude': lat,
            'longitude': lon,
            'risk_score': risk_score,
            'risk_level': risk_level,
            'probability': risk_score,
            'date': '2024-07-15'
        }
        predictions.append(prediction)

    return pd.DataFrame(predictions)

def create_historical_fires_dataframe():
    """
    Create synthetic historical fire data.

    Returns:
        pd.DataFrame: Historical fire data
    """
    fires = []

    
    for year in range(2015, 2024):
        num_fires = np.random.poisson(150)  # ~150 fires/year

        for i in range(num_fires):
            fire = {
                'fire_id': f'AK-{year}-{i:04d}',
                'year': year,
                'latitude': np.random.uniform(60, 68),
                'longitude': np.random.uniform(-165, -130),
                'size_acres': np.random.exponential(500),
                'cause': np.random.choice(['Lightning', 'Human', 'Unknown'],
                                        p=[0.7, 0.25, 0.05]),
                'discovery_date': f'{year}-06-15',
                'containment_date': f'{year}-07-15'
            }
            fires.append(fire)

    return pd.DataFrame(fires)

def create_risk_statistics(predictions_df, fires_df):
    """
    Create risk statistics for dashboard.

    Args:
        predictions_df: Prediction data
        fires_df: Historical fire data

    Returns:
        dict: Statistics
    """
    stats = {
        'total_predictions': len(predictions_df),
        'high_risk_count': len(predictions_df[predictions_df['risk_level'] == 'High Risk']),
        'moderate_risk_count': len(predictions_df[predictions_df['risk_level'] == 'Moderate Risk']),
        'low_risk_count': len(predictions_df[predictions_df['risk_level'] == 'Low Risk']),
        'no_risk_count': len(predictions_df[predictions_df['risk_level'] == 'No Risk']),
        'total_historical_fires': len(fires_df),
        'avg_fire_size': fires_df['size_acres'].mean(),
        'lightning_fires': len(fires_df[fires_df['cause'] == 'Lightning']),
        'human_fires': len(fires_df[fires_df['cause'] == 'Human'])
    }

    
    stats['high_risk_percentage'] = (stats['high_risk_count'] / stats['total_predictions']) * 100
    stats['moderate_risk_percentage'] = (stats['moderate_risk_count'] / stats['total_predictions']) * 100
    stats['low_risk_percentage'] = (stats['low_risk_count'] / stats['total_predictions']) * 100
    stats['no_risk_percentage'] = (stats['no_risk_count'] / stats['total_predictions']) * 100

    return stats

def generate_dashboard_report(stats, output_path="dashboard_report.html"):
    """
    Generate a comprehensive dashboard report.

    Args:
        stats (dict): Risk statistics
        output_path (str): Output report path
    """
    report_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Alaska Wildfire Risk Assessment Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            .header {{ text-align: center; color: #d32f2f; }}
            .stats-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin: 30px 0; }}
            .stat-card {{ background: #f5f5f5; padding: 20px; border-radius: 8px; text-align: center; }}
            .stat-number {{ font-size: 2em; font-weight: bold; color: #1976d2; }}
            .chart-container {{ margin: 30px 0; }}
            .footer {{ text-align: center; margin-top: 50px; color: #666; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1> Alaska Wildfire Risk Assessment Report</h1>
            <p>Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>

        <div class="stats-grid">
            <div class="stat-card">
                <h3>Total Predictions</h3>
                <div class="stat-number">{stats['total_predictions']}</div>
            </div>
            <div class="stat-card">
                <h3>High Risk Areas</h3>
                <div class="stat-number">{stats['high_risk_count']}</div>
                <small>({stats['high_risk_percentage']:.1f}%)</small>
            </div>
            <div class="stat-card">
                <h3>Historical Fires</h3>
                <div class="stat-number">{stats['total_historical_fires']}</div>
            </div>
            <div class="stat-card">
                <h3>Avg Fire Size</h3>
                <div class="stat-number">{stats['avg_fire_size']:.0f}</div>
                <small>acres</small>
            </div>
        </div>

        <div class="chart-container">
            <h2>Risk Distribution</h2>
            <div style="background: #f9f9f9; padding: 20px; border-radius: 8px;">
                <p><strong>High Risk:</strong> {stats['high_risk_percentage']:.1f}% of predicted areas</p>
                <p><strong>Moderate Risk:</strong> {stats['moderate_risk_percentage']:.1f}% of predicted areas</p>
                <p><strong>Low Risk:</strong> {stats['low_risk_percentage']:.1f}% of predicted areas</p>
                <p><strong>No Risk:</strong> {stats['no_risk_percentage']:.1f}% of predicted areas</p>
            </div>
        </div>

        <div class="chart-container">
            <h2>Fire Causes</h2>
            <div style="background: #f9f9f9; padding: 20px; border-radius: 8px;">
                <p><strong>Lightning-caused:</strong> {stats['lightning_fires']} fires ({stats['lightning_fires']/stats['total_historical_fires']*100:.1f}%)</p>
                <p><strong>Human-caused:</strong> {stats['human_fires']} fires ({stats['human_fires']/stats['total_historical_fires']*100:.1f}%)</p>
            </div>
        </div>

        <div class="footer">
            <p>This report was generated by the Alaska Wildfire Prediction System</p>
            <p>For more details, view the interactive GIS dashboard</p>
        </div>
    </body>
    </html>
    """

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_html)

    print(f"Dashboard report saved to: {output_path}")

if __name__ == "__main__":
    print("Creating GIS Dashboard for Alaska Wildfire Prediction...")

    
    predictions_df = create_predictions_dataframe(1000)
    historical_fires_df = create_historical_fires_dataframe()

   
    stats = create_risk_statistics(predictions_df, historical_fires_df)

    
    dashboard_map = create_fire_risk_map(predictions_df, historical_fires_df,
                                        output_path="gis_dashboard.html")

   
    generate_dashboard_report(stats, output_path="dashboard_report.html")

    print("\nGIS Dashboard created successfully!")
    print("Files generated:")
    print("- gis_dashboard.html: Interactive map dashboard")
    print("- dashboard_report.html: Statistical report")

    
    try:
        webbrowser.open('gis_dashboard.html')
        print("Dashboard opened in default browser")
    except:
        print("Please manually open gis_dashboard.html in your browser")
