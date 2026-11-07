"""
FINAL model (M3): the strongest predictors of the spatial and weather/season models combined.
Run from the repo root:   python scripts/final_model.py

    n_seatrout ~ NegBin, offset log(duration_h)
    log(rate) = season curve (season_sin1, season_cos1, season_sin2, season_cos2)
              + temp_anom          (warmer/colder than normal for that time of year)
              + veg_sparse_pct     (zone: share of sparse vegetation)

sub_sand_pct was dropped from M3 (no effect next to veg_sparse_pct in the first M3 run:
IRR 0.98, p = 0.68); M3_sand fits it again as a check.

Why these: see docs/results_evaluation.md. Season terms stay UNstandardised (they are
already between -1 and 1), so the fitted season curve can be printed directly.
temp_anom and the zone variables are z-standardised -> IRR per +1 SD.

Model steps (nested, each adds one block):
    M0_null -> M2s_season -> M2t_season_temp -> M3_final
    + checks: M3_sand (M3 + sand substrate), M3_onshore (M3 + onshore wind),
              M3_zone (season + temp + zone as category)

Needs: data/raw/weather cache (scripts/prepare_data.py), Fangstjournalen Excel.
Saves aggregated results only to results/tables/final_*.csv.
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
from isefjord.weather_covariates import load_hourly_weather, add_weather, add_season
from isefjord.coast import add_onshore_wind
from isefjord.regression import SPATIAL_M3, final_models, standardize, fit_all, predict, \
    compare_models, coef_table, check_collinearity, lr_test, season_curve

ROOT = Path(__file__).resolve().parents[1]  # scripts/ -> repo root
RAW = ROOT / "data/raw"
OUT = ROOT / "results/tables"
OUT.mkdir(parents=True, exist_ok=True)
BOUNDARY = RAW / "zones/isefjord_boundary.geojson"
DROP_FLAGGED = False  # True = sensitivity run without trips flagged by the cleanup (flag_any)

# ---- 1. data: zones, trips, weather, season, onshore wind ----------------------------------
cells = make_cells(split_isefjord(str(BOUNDARY)))
seagrass_from_categorical_raster(cells, str(RAW / "zones/DENMARK_SAV_2018_DHI.tif"))
substrate_from_polygons_layered(cells, layers=[
    (gpd.read_file(RAW / "zones/seabed_substrate_1m.shp"), "folk_5cl_t"),
    (gpd.read_file(RAW / "zones/seabed_substrate_250k.shp"), "folk_5cl_t")])
trips = load_clean_trips(RAW / "fangstjournalen/Data for Tom and Yoshua.xlsx",
                         drop_flagged=DROP_FLAGGED)
wx = load_hourly_weather()
df = add_weather(build_trip_table(trips, cells), wx)
df = add_onshore_wind(add_season(df, wx), BOUNDARY)

# ---- 2. zone variables: values per zone, and how similar sand and sparse vegetation are -----
ZONE_VARS = SPATIAL_M3 + ["sub_sand_pct"]
print("\n=== Zone variables across the 6 zones ===")
r = check_collinearity(df, ZONE_VARS, by_zone=True)
print(df.drop_duplicates("zone").set_index("zone")[ZONE_VARS].round(1).sort_index().to_string())
print(f"  r(veg_sparse_pct, sub_sand_pct) across zones = {r.loc['veg_sparse_pct', 'sub_sand_pct']:.2f}")

MODELS = final_models(SPATIAL_M3)
CONT = ["temp_anom", "onshore_ms", "sub_sand_pct"] + SPATIAL_M3  # standardised; season terms are not

# ---- 3. fit on all trips --------------------------------------------------------------------
df_std, _ = standardize(df, df, CONT)
fits = fit_all(df_std, MODELS)
comp = compare_models(fits)
steps = [("M0_null", "M2s_season", "season"),
         ("M2s_season", "M2t_season_temp", "temperature anomaly beyond season"),
         ("M2t_season_temp", "M3_final", "sparse vegetation beyond season + temperature"),
         ("M3_final", "M3_sand", "sand substrate beyond M3"),
         ("M3_final", "M3_onshore", "onshore wind beyond M3"),
         ("M3_final", "M3_zone", "(not nested) zone category instead of sparse vegetation")]
nested = pd.DataFrame([{"step": what, "small": a, "big": b, **lr_test(fits[a], fits[b])}
                       for a, b, what in steps])
nested.loc[nested["step"].str.startswith("(not nested)"), ["LR", "p"]] = float("nan")
coefs = coef_table(fits["M3_final"])
curve = season_curve(fits["M3_final"])

print("\n=== Model comparison (all trips) ===\n", comp.round(3).to_string())
print("\n=== What each block adds (LR test, smaller vs bigger model) ===\n",
      nested.round(4).to_string())
print("\n=== M3_final: effect sizes ===\n"
      "  temp_anom / veg_sparse_pct: IRR per +1 SD. season_*: raw sin/cos terms, read them\n"
      "  together as the season curve below, not one by one.\n",
      coefs.round(3).to_string())
print("\n=== M3_final: season curve (relative catch rate, 1 = average time of year) ===\n",
      curve.round(2).to_string(index=False))

# ---- 4. 70/30 split by day: out-of-sample AUC -----------------------------------------------
tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
                      .split(df, groups=df["date"]))
train, test = standardize(df.iloc[tr_idx], df.iloc[te_idx], CONT)
fits_tr = fit_all(train, MODELS)
perf = pd.DataFrame([{
    "model": name, "n_train": len(train), "n_test": len(test),
    "AUC_test": roc_auc_score(test["caught"], predict(fits_tr[name], test)["p_catch"]),
} for name in MODELS])
print("\n=== Test set (30 %): AUC of P(>=1 sea trout) ===\n", perf.round(3).to_string())

# ---- 5. aggregated results only (data stays confidential) -----------------------------------
comp.to_csv(OUT / "final_model_comparison.csv", index=False)
nested.to_csv(OUT / "final_nested_lr.csv", index=False)
coefs.to_csv(OUT / "final_coefficients.csv")
curve.to_csv(OUT / "final_season_curve.csv", index=False)
perf.to_csv(OUT / "final_test_auc.csv", index=False)
print(f"\nSaved final_*.csv to {OUT}")
