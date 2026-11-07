# Evaluation of all models (M1, M2, M2s/M2b, final model M3)

Runs of 07-11-2026: `scripts/quick_spatial.py`, `scripts/quick_weather.py`,
`scripts/quick_weather_season.py` and `scripts/final_model.py`, all with
Yoshua's cleanup (`preprocess_fangstjournalen.py` + `trip_input_adapter.py`) via
`clean_trips.py`, `DROP_FLAGGED = False`. How to read the columns: see
`docs/regression_explained.md`. Only aggregated numbers are reported here.

## Data that went into the models

| Step | Count |
|---|---|
| Rows in the raw export | 2622 |
| Rows after Yoshua's cleanup (one row per catch) | 2336 |
| Trips (catch rows merged per trip_id) | 2166 |
| Trips removed: duration outside 0.25-10 h | 46 |
| Trips removed: > 1000 m from Isefjord (zone assignment) | 56 |
| **Trips in the spatial model** | **2064** |
| Trips removed: no weather data (after the end of the DMI download) | 1 |
| **Trips in the weather model** | **2063** |

- 40 % of trips caught at least one sea trout; 1660 sea trout in total.
- 513 trips have no start/end time (only fishing hours). They are placed in the
  06-20 window of their trip date; their weather is the mean of that day window.
- The adapter warning "193 rows share date/start/end" refers to catch rows of the
  same trip. After merging by trip_id only 16 trips share date/start/end with another
  trip, and none of them is identical in coordinates and catch (likely anglers fishing
  together), so there are no duplicate trips.
- Over-dispersion is strong in every model (alpha around 1.8): negative binomial is
  needed, Poisson would give far too small standard errors.

## Spatial model (M1)

| Model | dAIC vs null | LR test p | pseudo-R2 | Test AUC |
|---|---|---|---|---|
| M0_null | 0 | - | 0 | 0.529 |
| M1_spatial (veg_total_pct + sub_hard_pct) | -0.7 | 0.097 | 0.001 | 0.534 |
| M1b_zone (zone as category) | **-37.8** | **< 0.001** | 0.009 | 0.549 |

**1. The zones do differ in catch rate.** M1b_zone is far better than the null model
(dAIC -37.8, LR test p < 0.001). So there is a real spatial signal at the 6-zone level.

**2. The current M1_spatial variables do not capture it.** veg_total_pct + sub_hard_pct
improve AIC by only 0.7 and are not significant together (p = 0.097). Of the two,
only sub_hard_pct has an effect (IRR 1.09 per SD, 95 % CI 1.01-1.19, p = 0.03);
veg_total_pct has none (IRR 0.99, p = 0.82).

**3. Other zone variables are much better.** One-at-a-time ranking:

| Variable | dAIC vs null | IRR per +1 SD | p |
|---|---|---|---|
| veg_sparse_pct | **-14.7** | 0.85 | < 0.001 |
| sub_sand_pct | **-9.4** | 0.87 | 0.001 |
| sub_mixed_sediment_pct | -2.6 | 1.09 | 0.032 |
| sub_hard_pct | -2.6 | 1.09 | 0.032 |
| veg_dense_pct | -0.6 | 1.07 | 0.11 |
| others | > 0 | ~1 | > 0.17 |

- Zones with more **sparse vegetation** have about 15 % lower catch rate per +1 SD;
  zones with more **sand substrate** about 13 % lower.
- sub_hard_pct and sub_mixed_sediment_pct give identical results: in these 6 zones the
  "hard" substrate is entirely mixed sediment, so they are the same variable.
- veg_total_pct and veg_sand_pct also give identical results: within a zone they add up
  to 100 %, so they carry the same information.

**4. Predictive power is low.** Test AUC 0.53-0.55 is only slightly above chance (0.5),
and pseudo-R2 is below 0.01 even for the zone model. Where an angler fishes changes the
expected catch rate, but it explains very little of whether a single trip catches a
fish. Most trip-to-trip variation is not explained by location.

**Caveats.** There are only 6 zones, so every zone variable has only 6 distinct values:
the results are associations between zones, not proof that sparse vegetation or sand
causes lower catches. The ranking was done on all trips, so picking the best variables
from it is optimistic; the 70/30 test should be repeated with the new choice.

## Weather model (M2)

| Model | dAIC vs null | LR test p | pseudo-R2 | Test AUC |
|---|---|---|---|---|
| M0_null | 0 | - | 0 | 0.540 |
| M2_weather (temp_mean, wind_speed_mean, wind_ns, wind_ew) | **+5.3** | 0.61 | 0.001 | 0.543 |

| Variable | IRR per +1 SD | 95 % CI | p | dAIC alone |
|---|---|---|---|---|
| wind_ns | 0.96 | 0.89-1.04 | 0.30 | +0.8 |
| temp_mean | 0.96 | 0.88-1.05 | 0.41 | +1.2 |
| wind_ew | 1.03 | 0.95-1.12 | 0.47 | +1.2 |
| wind_speed_mean | 0.99 | 0.91-1.07 | 0.71 | +1.8 |

**1. Weather during the trip does not explain catch rate.** M2 is *worse* than the null
model (dAIC +5.3: the 4 extra parameters are not paid back), the LR test is far from
significant (p = 0.61), every confidence interval contains 1, and no single weather
variable improves AIC. Test AUC is the same as the null model.

**2. Possible reasons** (to discuss in the report, not proven here):
- One station (Holbæk) for the whole fjord; air temperature, not water temperature.
- Wind direction is used fjord-wide (north/south, east/west). What probably matters for
  sea trout fishing is wind relative to the coast (onshore vs. offshore), which differs
  per zone and cannot be captured by one fjord-wide direction.
- Self-selection: anglers mostly go out in fishable weather, so trips cover only a narrow
  part of the weather range.
- 513 trips have unknown times; their weather is a 06-20 day mean, which blurs the signal.
- No season control (decision for M2). Temperature shows no effect even though it is
  strongly seasonal.

## Interim summary (M1, M2)

- **Space matters a little; fjord-wide weather without season does not.** Zone explains a
  significant but small part of catch rate; the best habitat variables are
  veg_sparse_pct and sub_sand_pct (both negative), not the ones currently in `SPATIAL`.
- Both models predict single-trip success only slightly better than chance (AUC <= 0.55).
- The season model below changes the weather conclusion: with season in the model,
  temperature anomaly does have an effect.

## Weather model with season (M2s, M2b)

`scripts/quick_weather_season.py`, same 2063 trips as M2.

| Model | dAIC vs null | LR test p | pseudo-R2 | Test AUC |
|---|---|---|---|---|
| M0_null | 0 | - | 0 | 0.540 |
| M2s_season (4 season terms) | **-60.9** | < 0.001 | 0.014 | **0.606** |
| M2b_weather_season (+ temp_anom, wind_speed_mean, onshore_ms) | **-68.7** | < 0.001 | 0.016 | **0.616** |

Nested test M2b vs M2s (what weather adds beyond season): LR = 13.8, df = 3,
**p = 0.003, dAIC -7.8**.

**1. Season is by far the strongest variable so far.** Season alone improves AIC by 61
(the zone model in M1: 38) and raises test AUC from 0.54 to 0.61, the first clear
improvement in out-of-sample prediction. Catch by month (aggregated):

| Month | Trips | Share with >= 1 sea trout | Mean CPUE (fish/h) |
|---|---|---|---|
| Jan | 88 | 23 % | 0.16 |
| Feb | 131 | 28 % | 0.33 |
| Mar | 258 | 29 % | 0.26 |
| **Apr** | 303 | **48 %** | **0.48** |
| May | 199 | 24 % | 0.15 |
| Jun | 87 | 26 % | 0.13 |
| Jul | 154 | 34 % | 0.29 |
| Aug | 152 | 45 % | 0.43 |
| **Sep** | 218 | **54 %** | **0.47** |
| **Oct** | 222 | **60 %** | **0.55** |
| Nov | 134 | 46 % | 0.50 |
| Dec | 117 | 30 % | 0.32 |

Two peaks: a short spring peak in **April** and a broader autumn peak **August-November**
(highest in October). The low is **May-June** (about 1 in 4 trips catches), with a smaller
winter low in January. This is why two harmonics are needed: the strongest single terms
are `season_cos2` (two peaks per year) and `season_sin1` (asymmetry: autumn > spring).

**2. Temperature does matter once the season is accounted for.** `temp_anom`: IRR 0.86 per
+1 SD (95 % CI 0.79-0.94, p < 0.001): trips that are warmer than normal for that time of
year catch about 14 % less per +1 SD. Raw temperature in M2 showed nothing because it
mostly tracks the season, and the season curve has two peaks, which a straight-line
temperature effect cannot represent. The anomaly separates "warmer than usual" from
"summer".

How the season terms work and why temperature only shows up together with season:
see `docs/regression_explained.md`, sections "How the season enters the model" and
"Why temperature showed no effect alone, but does with season".

**3. Wind does not make a clear difference.**
- `onshore_ms`: IRR 1.06 per +1 SD (95 % CI 0.98-1.15, p = 0.17). The direction fits the
  anglers' rule that onshore wind is better, but the effect is small and not significant;
  alone it does not improve AIC (dAIC -0.03).
- `wind_speed_mean`: no effect (IRR 1.05, p = 0.28).
- The weather gain of M2b over M2s therefore comes almost entirely from `temp_anom`.

**Caveats.** The season effect describes when catches are good, not why (fish movement,
water temperature, but also which anglers and techniques are active in each month).
Air temperature at one station stands in for water temperature. Onshore wind uses the
coast direction at the reported coordinates; trips with unknown time (513) get a
06-20 day mean, which blurs short-term weather. Test AUC 0.62 is still modest: most
single-trip variation remains unexplained.

## Choice of variables for M3 (combined model)

- **Season (4 terms: season_sin1, season_cos1, season_sin2, season_cos2):** the strongest
  predictor so far; always include all four together.
- **temp_anom:** clear effect beyond season; include.
- **Spatial part:** first run: veg_sparse_pct + sub_sand_pct (strongest single zone
  variables; max 2 because there are only 6 zones). After that run sub_sand_pct was dropped
  (no effect next to sparse vegetation, see below). Keep C(zone) as the reference.
- **Leave out:** wind_speed_mean, the fjord-wide wind direction (wind_ns, wind_ew) and
  temp_mean. onshore_ms is optional: not significant, but it is the variable the
  research question asks about, so it can be kept to show that it adds little.
- Re-run the 70/30 test for M3; the variable choice was made on all trips.

## Final model (M3), first run: with sub_sand_pct

`scripts/final_model.py`, same 2063 trips. Season terms not standardised; temp_anom and the
zone variables standardised. The two zone variables were not collinear across the zones
(|r| < 0.8). **Superseded by the second run below (sub_sand_pct dropped); the numbers here
are kept because they are the reason for that change.**

    log(catch rate) = season curve (4 terms) + temp_anom + veg_sparse_pct + sub_sand_pct
                      + offset log(duration_h)

### Model comparison

| Model | Predictors | dAIC vs null | Test AUC |
|---|---|---|---|
| M0_null | - | 0 | 0.540 |
| M2s_season | season | -60.9 | 0.606 |
| M2t_season_temp | season + temp_anom | -70.3 | 0.616 |
| **M3_final** | **season + temp_anom + veg_sparse_pct + sub_sand_pct** | **-77.4** | **0.620** |
| M3_onshore | M3 + onshore_ms | -77.1 | 0.621 |
| M3_zone | season + temp_anom + zone category | -92.4 | 0.622 |

### What each block adds (likelihood-ratio tests)

| Step | LR | df | p | dAIC |
|---|---|---|---|---|
| Season (null -> M2s) | 68.9 | 4 | < 0.001 | **-60.9** |
| Temperature anomaly beyond season (M2s -> M2t) | 11.4 | 1 | < 0.001 | **-9.4** |
| Zone habitat beyond season + temperature (M2t -> M3) | 11.1 | 2 | 0.004 | **-7.1** |
| Onshore wind beyond M3 (M3 -> M3_onshore) | 1.7 | 1 | 0.20 | +0.3 |
| Zone category instead of the 2 habitat variables (not nested) | - | 3 | - | -14.9 |

### Effects in M3_final

| Variable | IRR | 95 % CI | p | Meaning |
|---|---|---|---|---|
| temp_anom | 0.88 per +1 SD | 0.81-0.95 | 0.002 | Warmer than normal for the date -> about 12 % fewer sea trout per hour |
| veg_sparse_pct | 0.89 per +1 SD | 0.80-0.99 | 0.028 | Zones with more sparse vegetation -> about 11 % lower catch rate |
| sub_sand_pct | 0.98 per +1 SD | 0.88-1.09 | 0.68 | No effect once sparse vegetation is in the model |
| season terms | see curve | | | Read together as the curve below |

Season curve (relative catch rate, 1.0 = average time of year, other variables fixed):

| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.78 | 1.00 | 1.20 | 1.05 | 0.73 | **0.58** | 0.70 | 1.16 | **1.74** | **1.72** | 1.18 | 0.82 |

### Interpretation

1. **Season is the dominant factor.** It accounts for most of the improvement (dAIC -61 of
   -77). Expected catch rate in September/October is about 1.7x an average time of year and
   about 3x that of June (1.74 / 0.58). The spring peak is weaker and, in the smooth curve,
   spread over March-April (raw data: sharp peak in April, 48 % of trips; 2 harmonics are
   too smooth to reproduce such a narrow peak exactly).
2. **Temperature anomaly is the only weather variable that matters.** Warmer than normal
   for the time of year -> fewer fish (IRR 0.88). Wind (speed, fjord-wide direction, onshore
   component) adds nothing: onshore wind p = 0.20, AIC slightly worse.
3. **Habitat adds a small but significant part** (p = 0.004). Only sparse vegetation has
   a clear effect (negative); sand substrate's effect in the single ranking was shared with
   sparse vegetation and disappears when both are in the model. -> dropped in the second run.
   Why: there are only 6 zones, so each zone variable is just 6 numbers; sand and sparse
   vegetation are distributed similarly enough across them that, once sparse vegetation is
   in the model, sand has nothing left to explain.
4. **The zones differ in more than these 2 habitat variables.** Zone as a category fits
   clearly better (dAIC -14.9 vs. M3_final), so some zone differences come from things not
   measured here (e.g. depth, exposure, current, access, number of anglers). Zone as a
   category is not a habitat variable, though, so it cannot be transferred to other places;
   M3_final is the interpretable model.
5. **Predictive power stays modest.** Test AUC 0.62 (null 0.54): the model ranks a random
   successful trip above a random blank trip in 62 % of cases. Good for describing *when*
   and *where* catch rates are higher on average, not for predicting a single trip.

## Final model (M3), second run: sub_sand_pct dropped

    log(catch rate) = season curve (4 terms) + temp_anom + veg_sparse_pct + offset log(duration_h)

Change in `regression.py`: `SPATIAL_M3 = ["veg_sparse_pct"]`; `final_models()` now also fits
`M3_sand` (= M3 + sub_sand_pct) as a check, and `final_model.py` prints the correlation of
the two variables across the zones.

**Expected** (from the first run): AIC about 2 lower than the first M3 (one parameter less,
no loss of fit), test AUC about the same (0.62), the other effects nearly unchanged, and the
check `M3_sand vs M3_final` not significant.

**Results:** _to be filled in after running `python scripts/final_model.py`
(results/tables/final_*.csv)._

### Answer to the problem statement (preliminary)

Can physical-environment and weather variables predict recreational sea trout fishing in
Isefjord? **Partly.** Time of year is the strongest predictor, followed by temperature
anomaly and sparse vegetation of the zone; sand substrate and wind, including
onshore/offshore wind, do not help. Together they give a clear, significant improvement over a constant catch rate, but
single-trip prediction remains weak (AUC 0.62).

### Open points

- Fill in the results of the second M3 run (sub_sand_pct dropped).
- Sensitivity runs: `DROP_FLAGGED = True`; without the 513 unknown-time trips
  (`load_clean_trips(..., drop_time_unknown=True)`); a different `random_state` for the
  70/30 split (a single split gives one AUC value only).
- The season effect describes *when*, not *why* (fish behaviour vs. who fishes when).

