# `regression.py` explained

`src/isefjord/regression.py` holds the statistical model that all run scripts use
(`scripts/quick_spatial.py`, `scripts/quick_weather.py`, `scripts/quick_weather_season.py`,
`scripts/final_model.py`). This file explains the model, the constants and model sets,
how the season enters the model, and every function.

The other new modules (trip loading, weather, coast) are explained in
`docs/modules_explained.md`; the results are in `docs/results_evaluation.md`.

## The model in one paragraph

Every row is one fishing trip. The response is the number of sea trout caught
(`n_seatrout`, mostly 0). We fit a **negative-binomial GLM** with a **log link** and the
trip duration as **exposure (offset)**:

    n_seatrout_i ~ NegBin(mu_i, alpha)
    log(mu_i)    = log(duration_h_i) + b0 + b1*x1_i + ... + bk*xk_i

- **Why the offset `log(duration_h)`?** It fixes the coefficient of log-duration to 1, so
  the model really describes *catch per hour* (CPUE). A 4-hour trip is expected to catch
  twice as much as a 2-hour trip under the same conditions; long trips do not look
  "better" just because they are long.
- **Why negative binomial and not Poisson?** Catches are *over-dispersed*: many blank
  trips and a few trips with many fish, so the variance is much larger than the mean.
  The NB variance is `mu + alpha*mu^2`. `alpha` is estimated; `alpha -> 0` would mean
  Poisson is enough. Our fits give alpha around 1.3, so NB is clearly needed.
- **Why standardise predictors?** Every predictor is z-scored (mean 0, SD 1), so each
  coefficient means "effect of +1 standard deviation". Then `exp(coef)` is an
  **IRR (incidence rate ratio)**: IRR 1.20 = 20 % higher catch rate per +1 SD,
  IRR 0.80 = 20 % lower. Effects of different variables become comparable.
- **Probability of catching at least one fish** (used for AUC):
  `P(n >= 1) = 1 - (1 + alpha*mu)^(-1/alpha)`, i.e. one minus the NB probability of zero.

## Constants

| Name | Value | Meaning |
|---|---|---|
| `RESPONSE` | `"n_seatrout"` | Column with the catch count per trip (the y). |
| `EXPOSURE` | `"duration_h"` | Column with the trip duration in hours (the offset). |
| `SPATIAL` | `veg_total_pct`, `sub_hard_pct` | The two zone variables in the spatial model. Max 2, because there are only 6 zones = only 6 distinct values per variable. |
| `SPATIAL_CANDIDATES` | all `veg_*` and `sub_*` columns | Every zone variable, tested one at a time in the ranking. |
| `MODELS` | `M0_null`, `M1_spatial`, `M1b_zone` | Spatial model set (see below). |
| `WEATHER` | `temp_mean`, `wind_speed_mean`, `wind_ns`, `wind_ew` | Weather variables, imported from `weather_covariates.py`. |
| `WEATHER_MODELS` | `M0_null`, `M2_weather` | Weather model set (see below). |
| `SEASON` | `season_sin1`, `season_cos1`, `season_sin2`, `season_cos2` | Time of year as two yearly harmonics (one and two peaks per year), from `weather_covariates.py`. |
| `WEATHER_SEASON` | `SEASON` + `temp_anom`, `wind_speed_mean`, `onshore_ms` | Season + weather. `temp_anom` = temperature minus the normal for that time of year; `onshore_ms` = wind from the water onto the angler's shore (m/s), from `coast.py`. |
| `WEATHER_SEASON_MODELS` | `M0_null`, `M2s_season`, `M2b_weather_season` | Season / weather model set (see below). |
| `SPATIAL_M3` | `veg_sparse_pct` | Zone variable of the final model: the strongest single zone variable in the M1 ranking. `sub_sand_pct` (2nd strongest alone) was dropped because it had no effect next to it (first M3 run: IRR 0.98, p = 0.68); it is still fitted as a check (`M3_sand`). |
| `TIME_M3` | `SEASON` + `temp_anom` | Time part of the final model: season curve + warmer/colder than usual. |
| `final_models(spatial)` | see below | Final model set, as a function so the zone part can be changed in one place. |

### The models

| Model | Predictors | Question it answers |
|---|---|---|
| `M0_null` | none (intercept only) | Baseline: same catch rate per hour for every trip. Every other model is compared to this. |
| `M1_spatial` | `SPATIAL` | Do vegetation and hard substrate of the zone explain catch rate? |
| `M1b_zone` | `C(zone)` (zone as category) | Upper limit for *any* spatial model with these 6 zones: it lets every zone have its own rate. If `M1_spatial` is close to `M1b_zone`, the 2 variables capture most of the zone differences. |
| `M2_weather` | `WEATHER` | Do air temperature, wind speed and wind direction during the trip explain catch rate? |
| `M2s_season` | `SEASON` | How much does the time of year alone explain? Two harmonics allow a spring and an autumn peak. |
| `M2b_weather_season` | `WEATHER_SEASON` | Does weather explain anything *beyond* the season? Compare it with `M2s_season` using `lr_test`. |
| `M2t_season_temp` | `TIME_M3` | Season + temperature anomaly only (the two time variables that worked). |
| **`M3_final`** | `TIME_M3` + `SPATIAL_M3` | **The final model.** Season curve + temperature anomaly + sparse vegetation of the zone. |
| `M3_sand` | `M3_final` + `sub_sand_pct` | Check: does sand substrate add anything once sparse vegetation is in? (Reason it was dropped.) |
| `M3_onshore` | `M3_final` + `onshore_ms` | Check for the research question: does onshore wind add anything to the final model? |
| `M3_zone` | `TIME_M3` + `C(zone)` | Ceiling: the final model with zone as a category instead of sparse vegetation. If it is clearly better than `M3_final`, zones differ in ways the habitat variable does not capture. |

The final set is built in steps, each adding one block:
`M0_null -> M2s_season -> M2t_season_temp -> M3_final`. `lr_test` between consecutive steps
shows what each block contributes (`scripts/final_model.py` prints this as a table).

**Why the season terms come in sin/cos pairs:** day of year is circular (31 December is next to
1 January), so it cannot enter as a plain number. sin/cos of `2*pi*doy/365.25` describe one smooth
wave per year, sin/cos of twice that a second wave. Together they can form two peaks. Read them
together (as a curve over the year), not one coefficient at a time.

**Why `temp_anom` instead of temperature:** raw air temperature mostly tracks the season. With the
season already in the model, the useful question is "warmer or colder than usual for this time of
year?". The normal is a 2-harmonic fit to all 10 years of hourly Holbæk data.

## How the season enters the model

The model works on the log scale: `log(catch rate) = b0 + b1*x1 + ...`. A single number
like "day of year" cannot go in directly, for two reasons:

1. **The year is a circle.** 31 December (day 365) and 1 January (day 1) are neighbours,
   but as numbers they are as far apart as possible.
2. **The effect is not a straight line.** A straight line in day of year can only say
   "later in the year = better" (or worse). Sea trout catches go up and down twice
   (good in April and September-November, poor in May-June and January).

The solution is a **Fourier series**: the position in the year `f` (0 = 1 January,
0.5 = early July, 1 = back to 1 January) is turned into four columns

    season_sin1 = sin(2*pi*f)     season_cos1 = cos(2*pi*f)     one wave per year
    season_sin2 = sin(4*pi*f)     season_cos2 = cos(4*pi*f)     two waves per year

and the model fits one coefficient for each:

    season part of log(rate) = b1*sin(2*pi*f) + b2*cos(2*pi*f) + b3*sin(4*pi*f) + b4*cos(4*pi*f)

- Each term is a wave that ends where it started, so 31 December joins 1 January smoothly.
- A sin + cos pair of the same frequency together make a wave **with any timing**: the ratio
  of the two coefficients shifts where the peak falls, their size sets how strong it is.
  (Details: "Why a sine AND a cosine" below.)
- The one-wave pair can make **one** peak per year, the two-wave pair adds a **second** peak.
  Added together they can form the observed pattern: a spring peak, an autumn peak, and
  two lows of different depth.

### Why a sine AND a cosine?

**1. One column cannot tell all dates apart.** Think of the year as a clock face
(1 January at the top, going round once per year):

| Date | `season_sin1` | `season_cos1` |
|---|---|---|
| 1 January | 0 | +1 |
| 1 April | +1 | 0 |
| 1 July | 0 | -1 |
| 1 October | -1 | 0 |

- With **only cos**, 1 April and 1 October both get 0: the model could not tell spring
  from autumn.
- With **only sin**, 1 January and 1 July both get 0: winter and summer would look the same.
- With **both**, every date has its own pair of numbers, like the two coordinates
  (across, up) of a clock hand.

**2. The model must be free to choose when the peak is.** A pure sine always peaks on
about 1 April, a pure cosine always on 1 January. Neither fits if the best fishing is in
October. But `a*sin + b*cos` is always again one wave of the same shape, and the ratio of
`a` to `b` moves its peak to any date (the size of `a` and `b` sets its height). The model
does not need to know the best month in advance: it estimates `a` and `b` from the catches,
and that places the peak.

**3. The second pair does the same for the second peak.** `season_sin2` / `season_cos2`
go round twice per year (two peaks, two lows); their two weights decide when. The sum of
both pairs can form a short spring peak, a bigger autumn peak and two lows of different
depth, as in the data.

`f` comes from each trip's local start time (`weather_covariates._year_fraction`). The four
terms always go into the model **together**: a single season coefficient means nothing on
its own (it is only one quarter of the curve). To read the result, look at the fitted curve:
`season_curve(res)` (used by `scripts/final_model.py`) evaluates the four terms in the middle
of every month and prints the relative catch rate (1.0 = average time of year, 1.3 = 30 %
better, 0.7 = 30 % worse). In the final model the season terms are **not** standardised
(they are already between -1 and 1), so this curve can be computed straight from the
coefficients.

## Why temperature showed no effect alone, but does with season

This is about *which* temperature variable is used and *what else* is in the model.

**Weather model without season (M2) used raw temperature.** Look at the catch by month
together with the normal Holbæk air temperature for that month:

| Month | Normal air temp | Trips with >= 1 sea trout |
|---|---|---|
| January | about 2 °C | 23 % (poor) |
| April | about 8 °C | 48 % (good) |
| June | about 16 °C | 26 % (poor) |
| August | about 17 °C | 45 % (good) |
| October | about 10 °C | 60 % (good) |

June and August have almost the **same temperature**, but very **different catches**.
April and October (cool) are good, but January (cold) is poor and August (warm) is good too.
There is no "warmer = better" or "warmer = worse" line through these points, so a model
with one straight-line temperature coefficient finds an effect of about zero. Raw
temperature mostly says "what time of year is it", and it says it badly, because it cannot
tell spring from autumn or June from August.

**Season model (M2b) uses the season curve plus the temperature anomaly.**

1. The season terms first describe the typical catch rate for each date (the curve above).
2. `temp_anom` = trip temperature minus the **normal** temperature for that date
   (`temp_normal()`, fitted to all 10 years of hourly data). It answers a different question:
   *on this date, was it warmer or colder than usual?* A warm day in April and a warm day in
   October both have a positive anomaly, although one is 10 °C and the other 15 °C.

With the date already handled by the season curve, the model can compare trips on similar
dates, and there the pattern is clear: warmer than usual = fewer sea trout (about 14 % less
per +1 SD in M2b). This effect was hidden in M2 because raw temperature mixed it up with the
much larger, non-linear season effect.

Short version: **season explains *when* catches are good; temperature anomaly explains
*which days* within that time are better or worse.** Wind (speed, direction, onshore) did not
improve the model in either version.

## Functions

### `check_collinearity(df, cols, by_zone=True)`

**What:** Computes the correlation matrix of `cols` and prints a warning for every pair
with |r| > 0.8.

**Why:** Two strongly correlated predictors cannot be separated by the model; their
coefficients become unstable and their standard errors explode. If a pair is flagged,
keep only one of them.

**`by_zone`:** `True` (default, spatial variables) correlates across the 6 *zones*
(one row per zone), because a zone variable has only 6 distinct values. `False` (weather)
correlates across all trips.

**Returns:** the correlation matrix (DataFrame).

### `standardize(train, test, cols)`

**What:** z-scores each column in `cols`: `(x - mean) / sd`.

**Important detail:** mean and SD are taken from the **training** data only and then
applied to both train and test. Using the test data to compute them would leak
information from the test set into the model. If a column has SD 0, it uses SD 1 to
avoid dividing by zero.

**Returns:** standardised copies `(train, test)`; the inputs are not changed.
When fitting on all trips, call it as `standardize(df, df, cols)`.

### `fit_nb(train, predictors)`

**What:** Fits one negative-binomial model with statsmodels:
`n_seatrout ~ x1 + x2 + ...` with `exposure = duration_h` (statsmodels takes the log
itself). With an empty predictor list the formula is `n_seatrout ~ 1` (null model).
Categorical terms like `C(zone)` work too, because it uses a formula.

**Returns:** the fitted statsmodels result (`.params`, `.pvalues`, `.aic`, `.llf`, ...).
`params["alpha"]` is the estimated over-dispersion.

### `fit_all(train, models=MODELS)`

**What:** Calls `fit_nb` for every entry of a model dictionary.
Default is the spatial set `MODELS`; the weather script passes `WEATHER_MODELS`.

**Returns:** `{model name: fitted result}`.

### `predict(res, df)`

**What:** Uses a fitted model to predict for each trip in `df`:

| Column | Meaning |
|---|---|
| `mu` | Expected number of sea trout for that trip (includes its duration). |
| `cpue_pred` | Expected catch per hour = `mu / duration_h`. |
| `p_catch` | Probability of catching at least one sea trout = `1 - (1 + alpha*mu)^(-1/alpha)`. |

`p_catch` is what the scripts feed into `roc_auc_score` to get the test AUC.

### `compare_models(fits)`

**What:** One row per model with the numbers needed to say whether it beats the null
model. `fits` must contain `"M0_null"`. Sorted by AIC (best first).

| Column | Meaning |
|---|---|
| `n_params` | Number of estimated parameters (predictors + intercept + alpha). |
| `logLik` | Log-likelihood (higher = fits the data better). |
| `AIC` | `2*n_params - 2*logLik`: fit with a penalty for extra parameters. Lower is better. |
| `dAIC_vs_null` | AIC minus null AIC. Below about -2 = real improvement; below -10 = strong. |
| `pseudo_R2` | McFadden: `1 - logLik / logLik_null`. 0 = no better than null. Values are always small for count data; 0.2-0.4 would already be excellent. |
| `LR_vs_null` | Likelihood-ratio statistic `2*(logLik - logLik_null)`. |
| `p_vs_null` | p-value of the LR test (chi-square, df = number of extra predictors). Small = model is significantly better than null. Empty for the null model itself. |
| `alpha` | Over-dispersion of that model. |

### `lr_test(small, big)`

**What:** Likelihood-ratio test between two *nested* models, where `big` contains all predictors of
`small` plus extra ones (e.g. `M2s_season` vs `M2b_weather_season`). Answers: do the extra
predictors improve the fit?

**Returns:** dict with `LR` (`2*(logLik_big - logLik_small)`), `df` (number of extra predictors),
`p` (chi-square), `dAIC` (AIC big minus AIC small; negative = big is better).
`compare_models` does the same test, but always against the null model.

### `coef_table(res)`

**What:** Effect sizes of one fitted model. Intercept and alpha are removed; rows are
sorted by absolute effect size.

| Column | Meaning |
|---|---|
| `coef` | Raw coefficient on the log scale (per +1 SD). |
| `IRR` | `exp(coef)`: multiplicative change in catch rate per +1 SD. |
| `IRR_low`, `IRR_high` | 95 % confidence interval of the IRR. If it contains 1, the effect is not clearly different from zero. |
| `p` | p-value of the coefficient (Wald test). |

### `final_models(spatial=SPATIAL_M3)`

**What:** Returns the final model set (`M0_null`, `M2s_season`, `M2t_season_temp`,
`M3_final`, `M3_sand`, `M3_onshore`, `M3_zone`, see the table above) as
`{name: predictor list}`. `spatial` is the list of zone variables in `M3_final`
(default `SPATIAL_M3` = `veg_sparse_pct`).

### `season_curve(res, terms=SEASON, n_points=12)`

**What:** Turns the four fitted season coefficients into a readable curve: the relative catch
rate in the middle of each month.

    g(month)  = b_sin1*sin(2*pi*f) + b_cos1*cos(2*pi*f) + b_sin2*sin(4*pi*f) + b_cos2*cos(4*pi*f)
    rel_rate  = exp(g - mean of g over the year)

`rel_rate` 1.0 = an average time of year, 1.7 = 70 % more fish per hour, 0.6 = 40 % fewer,
with all other variables held fixed.

**Important:** only valid if the season terms were **not** standardised (as in
`final_model.py`), because the formula uses the raw sin/cos values.

### `rank_single(df, null_res, candidates=SPATIAL_CANDIDATES)`

**What:** Fits `n_seatrout ~ ONE variable` for each candidate (standardised inside the
function) and ranks them by AIC. Variables with fewer than 2 distinct values are skipped
(e.g. a substrate type that occurs in no zone). Pass `candidates=WEATHER` for the weather
variables.

**Why:** Shows which single variable explains the most on its own, without the
variables competing with each other in one model.

**Columns:** `variable`, `AIC`, `dAIC_vs_null`, `IRR_per_SD`, `p`.

**Caution:** for zone variables there are only 6 zones, so this is an association,
not proof of cause.

`rank_spatial_single` is the old name of this function and still works.

## How the scripts use it

1. Build the trip table: `clean_trips.load_clean_trips` -> `features.build_trip_table`, plus
   `weather_covariates.add_weather` / `add_season` and `coast.add_onshore_wind` for weather.
2. `check_collinearity` on the predictors.
3. All trips: `standardize(df, df, cols)` -> `fit_all` -> `compare_models`, `coef_table`,
   `rank_single` (and in `final_model.py`: `lr_test` per step, `season_curve`).
   In `final_model.py` the season terms are not standardised (they are already -1..1).
4. Test: 70/30 split **by day** (`GroupShuffleSplit` on `date`, so trips from the same day
   are never split between train and test) -> `standardize(train, test, cols)` ->
   `fit_all(train)` -> `predict` on test -> AUC of `p_catch` vs. `caught`.
   AUC 0.5 = random guessing, 1.0 = perfect.
5. Save only aggregated tables to `results/tables`.
