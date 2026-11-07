"""
Weather-only sea trout model. Run from the repo root:   python scripts/quick_weather.py

Needs the cached DMI weather in data/raw/weather (run scripts/prepare_data.py once).

1. build the 6 zones + vegetation + substrate (only to get the SAME trips as quick_spatial.py)
2. load the Fangstjournalen trips cleaned by Yoshua's preprocess_fangstjournalen.py
   (+ trip_input_adapter.py), one row per trip (clean_trips.py)
3. trip table + weather averaged over each trip's hours (weather_covariates.py)
4. fit on ALL trips: null vs weather, coefficients, single-variable ranking
5. 70/30 split (by day): fit on 70 %, AUC on the 30 % test trips
6. save AGGREGATED results only to results/tables (weather_*.csv)
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from isefjord.split_equal_area import split_isefjord
from isefjord.cell import make_cells
from isefjord.assign_substrate import substrate_from_polygons_layered
from isefjord.assign_seagrass import seagrass_from_categorical_raster
from isefjord.clean_trips import load_clean_trips
from isefjord.features import build_trip_table
from isefjord.weather_covariates import add_weather, WEATHER
from isefjord.regression import WEATHER_MODELS, standardize, fit_all, predict, \
    compare_models, coef_table, rank_single, check_collinearity

ROOT = Path(__file__).resolve().parents[1]  # scripts/ -> repo root
RAW = ROOT / "data/raw"
OUT = ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)
DROP_FLAGGED = False  # True = sensitivity run without trips flagged by the cleanup (flag_any)

# 1. zones (so the trip set matches the spatial model)
cells = make_cells(split_isefjord(str(RAW / "zones/isefjord_boundary.geojson")))
seagrass_from_categorical_raster(cells, str(RAW / "zones/DENMARK_SAV_2018_DHI.tif"))
substrate_from_polygons_layered(cells, layers=[
    (gpd.read_file(RAW / "zones/seabed_substrate_1m.shp"), "folk_5cl_t"),
    (gpd.read_file(RAW / "zones/seabed_substrate_250k.shp"), "folk_5cl_t")])

# 2.-3. trips + weather
trips = load_clean_trips(RAW / "fangstjournalen/Data for Tom and Yoshua.xlsx",
                         drop_flagged=DROP_FLAGGED)
df = add_weather(build_trip_table(trips, cells))
check_collinearity(df, WEATHER, by_zone=False)
print("\n=== Weather during trips (summary) ===\n",
      df[WEATHER + ["n_weather_hours"]].describe().round(2).to_string())

# 4. all trips
df_std, _ = standardize(df, df, WEATHER)
fits = fit_all(df_std, WEATHER_MODELS)
comp = compare_models(fits)
coefs = coef_table(fits["M2_weather"])
ranking = rank_single(df, fits["M0_null"], candidates=WEATHER)
print("\n=== Null vs weather model (all trips) ===\n", comp.round(3).to_string())
print("\n=== Weather model M2: effect sizes ===\n", coefs.round(3).to_string())
print("\n=== Single weather variables, ranked by AIC ===\n", ranking.round(3).to_string())

# 5. 70/30 split by day -> does the weather model predict a catch better than the null model?
tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
                      .split(df, groups=df["date"]))
train, test = standardize(df.iloc[tr_idx], df.iloc[te_idx], WEATHER)
fits_tr = fit_all(train, WEATHER_MODELS)
perf = pd.DataFrame([{
    "model": name,
    "n_train": len(train), "n_test": len(test),
    "AUC_test": roc_auc_score(test["caught"], predict(fits_tr[name], test)["p_catch"]),
} for name in WEATHER_MODELS])
print("\n=== Test set (30 %): AUC of P(>=1 sea trout) ===\n", perf.round(3).to_string())

# 6. aggregated results only (data stays confidential)
comp.to_csv(OUT / "weather_model_comparison.csv", index=False)
coefs.to_csv(OUT / "weather_coefficients.csv")
ranking.to_csv(OUT / "weather_single_ranking.csv", index=False)
perf.to_csv(OUT / "weather_test_auc.csv", index=False)
