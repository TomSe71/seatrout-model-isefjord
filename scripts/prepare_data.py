import geopandas as gpd
from datetime import datetime, timezone
from pathlib import Path

from isefjord.split_equal_area import split_isefjord
from isefjord.cell import make_cells
from isefjord.plot_cells import plot_cells, load_points
from isefjord.assign_substrate import substrate_from_polygons_layered
from isefjord.assign_seagrass import seagrass_from_categorical_raster
from isefjord.fetch_isefjord_weather import find_closest_station, fetch_all_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # scripts/ -> repo root




cells = make_cells(split_isefjord(f"{PROJECT_ROOT}/data/raw/zones/isefjord_boundary.geojson")) # create the cells

seagrass_from_categorical_raster(cells, f"{PROJECT_ROOT}/data/raw/zones/DENMARK_SAV_2018_DHI.tif") # populate cells with vegetation data

substrate_from_polygons_layered(cells,
                                layers=[(gpd.read_file(f"{PROJECT_ROOT}/data/raw/zones/seabed_substrate_1m.shp"), "folk_5cl_t"),
                                        (gpd.read_file(f"{PROJECT_ROOT}/data/raw/zones/seabed_substrate_250k.shp"), "folk_5cl_t")],
                                ) # populate cells with substrate data

# check cell.py for available attributes spatial cell attributes




"""
Common climateData parameterIds at hourly resolution (note: these
names differ from the raw metObs ones, e.g. temp_dry -> mean_temp):
mean_temp         - mean air temperature (deg C)
mean_wind_speed    - mean wind speed (m/s)
max_wind_speed_3sec - max wind gust (m/s)
mean_wind_dir      - mean wind direction (deg)
mean_relative_hum   - mean relative humidity (%)
mean_pressure       - mean air pressure (hPa)
Full list: https://opendatadocs.dmi.govcloud.dk/en/Data/Climate_Data/Parameters_for_Stations
"""
parameters = ["mean_temp", "mean_wind_speed", "mean_wind_dir"] # choose which parameters we want

# Full 10-year span - fetched (and cached to parquet) ONCE regardless
# of how many windows you need to pull from it afterward.
# Might need to delete and rerun though if start and end dates are changed.
# Takes a little time the first time!
history_start = datetime(2015, 2, 28, tzinfo=timezone.utc)
history_end = datetime(2026, 9, 16, tzinfo=timezone.utc)
full_history = fetch_all_parameters(
    find_closest_station(), parameters, history_start, history_end
)




"""
For plotting/visualizing Isefjord cells. 
Function plot_cells() is adaptive to take in optional parameters in addition to cell geometry,
i.e. raw Fangstjournalen coordinate points, seabed substrate, and eelgrass coverage
"""
points = load_points(f"{PROJECT_ROOT}/data/raw/fangstjournalen/Data for Tom and Yoshua.xlsx", lat_col="Latitude", lon_col="Longitude")
plot_cells(cells, points=points, show_substrate=True, save_path=f"{PROJECT_ROOT}/data/processed/isefjord.png")