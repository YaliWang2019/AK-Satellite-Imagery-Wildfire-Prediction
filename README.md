# Proposal

## Data Extraction

For each wildfire event, we extract satellite imagery capturing environmental conditions **strictly prior to ignition**.

Given an event with location `(latitude, longitude)` and date `t_event`, we:

1. Define a temporal window: [t_event - Δt, t_event - 1 day] ensuring no same-day or post-event data is included.

2. Define a spatial region using a bounding box around the event location.

3. Query Sentinel-2 Level-2A imagery from the Microsoft Planetary Computer:
- Bands: B04 (Red), B08 (NIR)
- Cloud cover < 20%

4. Sort retrieved images by acquisition time (most recent first) and retain the top `N` samples.

This results in a set of satellite images representing the **pre-fire conditions** for each event, suitable for spatiotemporal modeling.