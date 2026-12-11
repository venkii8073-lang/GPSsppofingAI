"""Geospatial helpers for global ship locations and Google Maps links."""

from __future__ import annotations

import html
from typing import Optional

import folium
import pandas as pd


def google_maps_url(lat: float, lon: float) -> str:
    """Return a canonical Google Maps pin URL for global latitude/longitude."""
    return f"https://www.google.com/maps?q={float(lat):.6f},{float(lon):.6f}"


def format_dms(value: float, *, is_lat: bool) -> str:
    """Format decimal degrees into degrees/minutes/seconds with hemisphere."""
    hemi = ("N" if value >= 0 else "S") if is_lat else ("E" if value >= 0 else "W")
    abs_val = abs(float(value))
    deg = int(abs_val)
    minutes_full = (abs_val - deg) * 60.0
    mins = int(minutes_full)
    secs = (minutes_full - mins) * 60.0
    return f"{deg}°{mins:02d}'{secs:04.1f}\"{hemi}"


def summarize_global_vessel_locations(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each ship's latest global coordinates, status, and Google Maps link."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "Vessel_ID",
                "Observation_Timestamp",
                "Latitude",
                "Longitude",
                "Coordinates_DMS",
                "SOG",
                "Max_Spoofing_Prob",
                "Latest_Action",
                "Points",
                "Google_Maps",
            ]
        )

    rows = []
    for vessel_id, group in df.groupby("Vessel_ID", sort=False):
        ordered = group.sort_values("Observation_Timestamp")
        latest = ordered.iloc[-1]
        lat = float(latest["Latitude"])
        lon = float(latest["Longitude"])
        rows.append(
            {
                "Vessel_ID": str(vessel_id),
                "Observation_Timestamp": str(latest["Observation_Timestamp"]),
                "Latitude": lat,
                "Longitude": lon,
                "Coordinates_DMS": f"{format_dms(lat, is_lat=True)}, {format_dms(lon, is_lat=False)}",
                "SOG": float(latest["SOG"]),
                "Max_Spoofing_Prob": float(ordered["Spoofing_Prob"].max()),
                "Latest_Action": str(latest["Action"]),
                "Points": len(ordered),
                "Google_Maps": google_maps_url(lat, lon),
            }
        )

    return pd.DataFrame(rows)


def _action_color(action: str) -> str:
    if action in {"CONFIRMED", "CONFIRMED_DEDUPLICATED"}:
        return "red"
    if action == "PENDING":
        return "orange"
    return "green"


def build_global_ship_folium_map(
    df: pd.DataFrame,
    *,
    selected_vessel_id: Optional[str] = None,
) -> folium.Map:
    """Build an interactive global Folium map with Google tile layers and ship popups."""
    if df.empty:
        return folium.Map(location=[20.0, 0.0], zoom_start=2, tiles="OpenStreetMap")

    # Center globally or focus on selected vessel
    if selected_vessel_id and selected_vessel_id in set(df["Vessel_ID"].astype(str)):
        focus_df = df[df["Vessel_ID"].astype(str) == selected_vessel_id]
        center_lat = float(focus_df["Latitude"].iloc[-1])
        center_lon = float(focus_df["Longitude"].iloc[-1])
        zoom = 7
    else:
        center_lat = float(df["Latitude"].mean())
        center_lon = float(df["Longitude"].mean())
        zoom = 2

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles=None,
        control_scale=True,
    )

    # Google Maps & OpenStreetMap layers
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
        attr="Google Maps",
        name="Google Maps (Roadmap)",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        attr="Google Satellite Hybrid",
        name="Google Satellite (Hybrid)",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
    ).add_to(m)

    # Plot per-vessel trajectories and latest global marker
    for vessel_id, group in df.groupby("Vessel_ID", sort=False):
        ordered = group.sort_values("Observation_Timestamp")
        coords = ordered[["Latitude", "Longitude"]].values.tolist()
        latest = ordered.iloc[-1]
        action = str(latest["Action"])
        color = _action_color(action)

        if len(coords) >= 2:
            folium.PolyLine(
                locations=coords,
                color=color,
                weight=2.5,
                opacity=0.75,
                tooltip=f"Track: {html.escape(str(vessel_id))}",
            ).add_to(m)

        lat = float(latest["Latitude"])
        lon = float(latest["Longitude"])
        gmap_link = google_maps_url(lat, lon)
        safe_vid = html.escape(str(vessel_id))
        safe_ts = html.escape(str(latest["Observation_Timestamp"]))
        safe_action = html.escape(action)
        popup_html = (
            f"<div style='min-width:210px;font-family:sans-serif;font-size:12px;'>"
            f"<b>Vessel:</b> {safe_vid}<br>"
            f"<b>Status:</b> <span style='color:{color};font-weight:bold'>{safe_action}</span><br>"
            f"<b>Spoofing Prob:</b> {float(latest['Spoofing_Prob']):.3f}<br>"
            f"<b>Global Lat/Lon:</b> {lat:.5f}, {lon:.5f}<br>"
            f"<b>SOG / COG:</b> {float(latest['SOG']):.1f} kn / {float(latest['COG']):.1f}°<br>"
            f"<b>Timestamp:</b> {safe_ts}<br><br>"
            f"<a href='{gmap_link}' target='_blank' rel='noopener noreferrer'>"
            f"Open in Google Maps &nearr;</a>"
            f"</div>"
        )
        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{vessel_id} ({action}, p={float(latest['Spoofing_Prob']):.2f})",
            icon=folium.Icon(color=color, icon="ship", prefix="fa"),
        ).add_to(m)

    if not selected_vessel_id and len(df) > 1:
        min_lat, max_lat = float(df["Latitude"].min()), float(df["Latitude"].max())
        min_lon, max_lon = float(df["Longitude"].min()), float(df["Longitude"].max())
        if (max_lat - min_lat) > 0.01 or (max_lon - min_lon) > 0.01:
            m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]], padding=(25, 25))

    folium.LayerControl().add_to(m)
    return m
