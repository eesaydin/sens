import webbrowser
from datetime import datetime, timedelta
from pathlib import Path

import folium
from folium.plugins import HeatMap

from ...config import HEATMAP_HTML_PATH
from ..api.kandilli import fetch_date_range_quakes


def generate_heatmap(
    days: int = 30, output_path: Path = HEATMAP_HTML_PATH, open_browser: bool = False
) -> str:
    """
    Fetches recent earthquakes from Kandilli API and renders an interactive dark-matter Folium heatmap.
    """
    print(f"Generating Seismic Heatmap (Past {days} Days)...")

    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    df = fetch_date_range_quakes(start_date, end_date, show_progress=True)
    print(f"Earthquakes to map: {len(df)}")

    if df.empty:
        print("No earthquake events found for the requested period.")
        return ""

    # Centered over the Sea of Marmara
    m = folium.Map(
        location=[40.8, 28.5],
        zoom_start=8,
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
    )

    # HeatMap density layer (weight proportional to magnitude)
    heat_data = [
        [row.latitude, row.longitude, float(row.magnitude) * 2.0] for row in df.itertuples()
    ]
    HeatMap(heat_data, radius=15, blur=10, max_zoom=10).add_to(m)

    # Circle markers for significant tremors (M >= 3.0)
    notable_quakes = df[df["magnitude"] >= 3.0]
    for row in notable_quakes.itertuples():
        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=float(row.magnitude) * 2.5,
            popup=f"<b>M{row.magnitude}</b><br>{row.location}<br>{row.date}",
            color="red",
            fill=True,
            fill_color="red",
            fill_opacity=0.75,
        ).add_to(m)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))
    print(f"Interactive map saved to: {output_path}")

    if open_browser:
        try:
            webbrowser.open(f"file://{output_path.resolve()}")
        except Exception:
            pass

    return str(output_path)


if __name__ == "__main__":
    generate_heatmap(days=30, open_browser=True)
