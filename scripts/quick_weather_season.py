"""
Weather model WITH season and onshore/offshore wind.
Run from the repo root:   python scripts/quick_weather_season.py

Needs the cached DMI weather in data/raw/weather (run scripts/prepare_data.py once).

Models (all negative binomial with log(duration) offset, see docs/regression_explained.md):
    M0_null             no predictors
    M2s_season          season only (2 yearly harmonics -> spring and autumn peak possible)
    M2b_weather_season  season + temp_anom + wind_speed_mean + onshore_ms

    temp_anom   air temperature minus the normal for that time of year (+ = warmer than usual)
    onshore_ms  wind component blowing from the water onto the angler's shore (m/s, - = offshore)

The key test is M2b vs M2s: does weather explain anything BEYOND the season?

1. zones + trips (same trips as quick_spatial.py), Yoshua's cleanup via clean_trips.py
2. weather per trip, season terms, temperature anomaly, onshore wind (coast.py)
3. fit on ALL trips: model comparison, M2b vs M2s, coefficients, single-variable ranking
4. 70/30 split (by day): AUC on the 30 % test trips
5. save AGGREGATED results only to results/tables (weather_season_*.csv)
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
from isefjord.weather_covariates import load_hourly_weather, add_weather, add_season, \
    WEATHER_SEASON
from isefjord.coast import add_onshore_wind
from isefjord.regression import WEATHER_SEASON_MODELS, standardize, fit_all, predict, \
    compare_models, coef_table, rank_single, check_collinearity, lr_test

ROOT = Path(__file__).resolve().parents[1]  # scripts/ -> repo root
RAW = ROOT / "data/raw"
OUT = ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)
BOUNDARY = RAW / "zones/isefjord_boundary.geojson"
DROP_FLAGGED = False  # True = sensitivity run without trips flagged by the cleanup (flag_any)

# 1. zones (so the trip set matches the spatial model) + trips
cells = make_cells(split_isefjord(str(BOUNDARY)))
seagrass_from_categorical_raster(cells, str(RAW / "zones/DENMARK_SAV_2018_DHI.tif"))
substrate_from_polygons_layered(cells, layers=[
    (gpd.read_file(RAW / "zones/seabed_substrate_1m.shp"), "folk_5cl_t"),
    (gpd.read_file(RAW / "zones/seabed_substrate_250k.shp"), "folk_5cl_t")])
trips = load_clean_trips(RAW / "fangstjournalen/Data for Tom and Yoshua.xlsx",
                         drop_flagged=DROP_FLAGGED)

# 2. weather + season + onshore wind
wx = load_hourly_weather()
df = add_weather(build_trip_table(trips, cells), wx)
df = add_season(df, wx)
df = add_onshore_wind(df, BOUNDARY)
check_collinearity(df, WEATHER_SEASON, by_zone=False)
print("\n=== Weather/season during trips (summary) ===\n",
      df[WEATHER_SEASON + ["temp_mean", "seaward_deg"]].describe().round(2).to_string())
season_by_month = (df.assign(month=df["start_utc"].dt.tz_convert("Europe/Copenhagen").dt.month)
                   .groupby("month").agg(trips=("caught", "size"), share_caught=("caught", "mean"),
                                         cpue=("cpue", "mean")))
print("\n=== Trips and catch by month (aggregated) ===\n", season_by_month.round(3).to_string())

# 3. all trips
df_std, _ = standardize(df, df, WEATHER_SEASON)
fits = fit_all(df_std, WEATHER_SEASON_MODELS)
comp = compare_models(fits)
nested = pd.DataFrame([{"test": "M2s_season vs M0_null", **lr_test(fits["M0_null"], fits["M2s_season"])},
                       {"test": "M2b_weather_season vs M2s_season",
                        **lr_test(fits["M2s_season"], fits["M2b_weather_season"])}])
coefs = coef_table(fits["M2b_weather_season"])
ranking = rank_single(df, fits["M0_null"], candidates=WEATHER_SEASON)
print("\n=== Model comparison (all trips) ===\n", comp.round(3).to_string())
print("\n=== Nested LR tests: what does each step add? ===\n", nested.round(4).to_string())
print("\n=== M2b: effect sizes (per +1 SD) ===\n", coefs.round(3).to_string())
print("\n=== Single variables, ranked by AIC (season terms alone are only half a cycle) ===\n",
      ranking.round(3).to_string())

# 4. 70/30 split by day
tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
                      .split(df, groups=df["date"]))
train, test = standardize(df.iloc[tr_idx], df.iloc[te_idx], WEATHER_SEASON)
fits_tr = fit_all(train, WEATHER_SEASON_MODELS)
perf = pd.DataFrame([{
    "model": name, "n_train": len(train), "n_test": len(test),
    "AUC_test": roc_auc_score(test["caught"], predict(fits_tr[name], test)["p_catch"]),
} for name in WEATHER_SEASON_MODELS])
print("\n=== Test set (30 %): AUC of P(>=1 sea trout) ===\n", perf.round(3).to_string())

# 5. aggregated results only (data stays confidential)
comp.to_csv(OUT / "weather_season_model_comparison.csv", index=False)
nested.to_csv(OUT / "weather_season_nested_lr.csv", index=False)
coefs.to_csv(OUT / "weather_season_coefficients.csv")
ranking.to_csv(OUT / "weather_season_single_ranking.csv", index=False)
perf.to_csv(OUT / "weather_season_test_auc.csv", index=False)
season_by_month.to_csv(OUT / "weather_season_by_month.csv")
