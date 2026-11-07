# Pipeline and new modules explained

How the run scripts get from the raw Fangstjournalen Excel to the model results, and what
every function in the modules added on 07-11-2026 does. The statistics (`regression.py`)
are explained separately in `docs/regression_explained.md`.

## Pipeline overview

```
data/raw/fangstjournalen/*.xlsx  (confidential, never committed)
   │  preprocess_fangstjournalen()   Yoshua: cleaning, flags        -> one row per CATCH
   │  to_trip_table_input()          Yoshua: UTC times, duration_h, n_seatrout
   │  load_clean_trips()             clean_trips.py                 -> one row per TRIP
   ▼
build_trip_table(trips, cells)       features.py: zone + zone habitat variables per trip
   │  add_weather()                  weather_covariates.py: DMI weather averaged over the trip
   │  add_season()                   weather_covariates.py: season terms + temperature anomaly
   │  add_onshore_wind()             coast.py: onshore/offshore wind at the trip's shore
   ▼
regression.py                        negative-binomial models, comparison, 70/30 test
   ▼
results/tables/*.csv                 aggregated results only (not committed: *.csv is in .gitignore)
```

## Run scripts (`scripts/`, run from the repo root)

| Script | What it does | Output |
|---|---|---|
| `prepare_data.py` | Builds the 6 zones, downloads/caches the DMI weather (once), plots the zones. Run first on a new computer. | `data/raw/weather/*.parquet`, `data/processed/isefjord.png` |
| `quick_spatial.py` | M1: null vs. zone habitat variables vs. zone category. | `spatial_*.csv` |
| `quick_weather.py` | M2: null vs. raw weather (temperature, wind speed, fjord-wide wind direction). | `weather_*.csv` |
| `quick_weather_season.py` | M2s/M2b: season alone, then season + temperature anomaly + wind speed + onshore wind. | `weather_season_*.csv` |
| `final_model.py` | **M3, the final model** (season + temperature anomaly + sparse vegetation), built in steps, with the season curve and checks (sand, onshore wind, zone category). | `final_*.csv` |

All model scripts use the same trips (Yoshua's cleanup via `clean_trips.py`) and the same
70/30 split (by day, `random_state=42`), so their results are comparable. Each script has
`DROP_FLAGGED = False` at the top; set it to `True` for a sensitivity run without trips
that Yoshua's cleanup flagged.

Setup on a new computer: `conda env create -f environment.yml`, `conda activate isefjord`,
`pip install -e .` (once; makes `import isefjord...` work), then `python scripts/prepare_data.py`.

---

## `src/isefjord/clean_trips.py`

Turns Yoshua's cleanup output into the trip table the models need. Yoshua's two files
(`preprocess_fangstjournalen.py`, `trip_input_adapter.py`) are used unchanged.

| Constant | Value | Meaning |
|---|---|---|
| `DAY_WINDOW` | `(6, 20)` | Local hours used for trips with unknown start/end time. |
| `MIN_HOURS`, `MAX_HOURS` | 0.25, 10 | Trips outside this duration are removed (they distort the catch-per-hour offset). |
| `CLEANED_XLSX` | `data/processed/fangstjournalen_cleaned.xlsx` | Where Yoshua's cleaned Excel (sheets Cleaned/Flagged/Removed/Species removed/Summary) is written. Not committed. |

### `load_clean_trips(xlsx, drop_flagged=False, drop_time_unknown=False, cleaned_xlsx=CLEANED_XLSX)`
The function the scripts call. Steps:
1. `preprocess_fangstjournalen(xlsx)` (Yoshua) - cleaning and flags.
2. `to_trip_table_input(df)` (Yoshua) - UTC times, `duration_h`, `n_seatrout`.
3. `catch_rows_to_trips` - one row per trip.
4. `_fill_unknown_times` - trips without start/end time get the 06-20 window.
5. Removes trips with duration outside 0.25-10 h or missing values; optionally flagged
   trips (`flag_any`) and/or unknown-time trips.

Prints how many trips were merged, removed and kept. Returns one row per trip with
`trip_id, start_utc, end_utc, duration_h, lat, lon, trip_date, n_seatrout, n_rows,
flag_*` (incl. `flag_any`, `flag_time_unknown`).

### `catch_rows_to_trips(rows)`
Yoshua's output has one row **per catch**; a trip with 3 catch entries has 3 rows. This
groups by `trip_id`: `n_seatrout` is **summed**; times, duration and date are identical within
a trip (checked); coordinates come from the **first** row (15 trips have catches at
different coordinates); a `flag_*` is True if **any** row of the trip has it. `n_rows` = number
of catch rows.

### `_fill_unknown_times(trips)`
Trips without start or end time (e.g. reported only with "hours of fishing") get
start = 06:00 and end = 20:00 local time on their trip date, converted to UTC. The offset
`duration_h` stays the reported fishing hours; only the weather is averaged over the
06-20 window. Marks them with `flag_time_unknown`.

---

## `src/isefjord/weather_covariates.py`

DMI hourly weather (one station, Holbæk 06156, for the whole fjord) turned into
per-trip variables, plus the season terms.

| Constant | Meaning |
|---|---|
| `WEATHER` | `temp_mean, wind_speed_mean, wind_ns, wind_ew` (M2) |
| `SEASON` | `season_sin1, season_cos1, season_sin2, season_cos2` (season curve) |
| `WEATHER_SEASON` | `SEASON + temp_anom, wind_speed_mean, onshore_ms` (M2b) |

### `load_hourly_weather(station_id="06156", weather_dir=data/raw/weather)`
Reads the cached parquet files written by `fetch_isefjord_weather.py` (via
`prepare_data.py`) into one hourly table (index = hour start, UTC) with `temp`,
`wind_speed`, `wind_dir`, and derived:
- `wind_ns = cos(dir)`, `wind_ew = sin(dir)`: wind direction as unit vector (+1 = wind
  **from** north / east). Calm hours (speed 0, which DMI reports as 0 deg) get 0/0 = no direction.
- `wind_from_n_ms`, `wind_from_e_ms`: the same, multiplied by wind speed (m/s). Used for the
  onshore wind.

### `trip_weather(trips, wx)`
Averages the hourly values over every hour bucket that overlaps the trip
(`[start_utc, end_utc)`; `start + duration_h` if there is no `end_utc`). Wind direction is
averaged as vectors (circular mean), because 359 deg and 1 deg are neighbours. Returns
`temp_mean, wind_speed_mean, wind_ns, wind_ew, wind_from_n_ms, wind_from_e_ms, n_weather_hours`.

### `add_weather(df, wx=None)`
Adds the `trip_weather` columns to the trip table and drops trips without weather
(1 trip: after the end of the DMI download).

### `add_season(df, wx=None)`
Call after `add_weather`. Adds:
- the four `SEASON` columns from each trip's local start time (`_year_fraction`); how they
  form the season curve: `docs/regression_explained.md`, "How the season enters the model";
- `temp_anom = temp_mean - normal temperature` at the middle of the trip (`temp_normal`).

### `temp_normal(wx)`
Fits the normal air temperature for each time of year: least squares of all ~100 000
hourly temperatures on 2 yearly harmonics (`_harmonics`). Returns a function
`times -> normal temperature`. Fitted normals at Holbæk (mid-month): Jan 2.1, Apr 7.8,
Jun 16.0, Jul 18.0, Aug 17.5, Oct 10.5 deg C.

### `_year_fraction(t)`, `_harmonics(f, k=2)`
Helpers: local time -> position in the year 0..1 (`day of year / 365.25`); and the
design matrix `[1, sin(2 pi f), cos(2 pi f), sin(4 pi f), cos(4 pi f)]`.

---

## `src/isefjord/coast.py`

Onshore/offshore wind needs to know, for every trip, **in which direction the water lies**.

| Constant | Value | Meaning |
|---|---|---|
| `RADIUS_M` | 2000 | Water within this radius around the trip point is used. |
| `MIN_OFFSET_M` | 100 | If the centre of that water is closer than this to the point, the point is in open water: no coast direction. |

### `seaward_bearing(lat, lon, boundary_path)`
For each trip point: take all fjord water (`isefjord_boundary.geojson`) within 2 km,
compute its centroid, and return the compass bearing from the point to that centroid
(0 = north, 90 = east). A shore angler on the west side of the fjord gets roughly east
(the water lies east of them), on the east side roughly west. Points in open water -> NaN.
Results are cached per location (many trips share one). Spot checks with known places:
Lommestenen (west shore) 59 deg, Kyndbyværket (east shore) 309 deg, Alholm (east shore)
252 deg, Skansehage (north tip) 149 deg, mid-fjord: none.

### `add_onshore_wind(df, boundary_path)`
Adds `seaward_deg`, `onshore_ms`, `flag_open_water`:

    onshore_ms = wind_from_n_ms * cos(seaward) + wind_from_e_ms * sin(seaward)

= the part of the trip's mean wind vector that blows **from the water onto the shore**
where the angler stands (m/s). Positive = onshore, negative = offshore, 0 = along the shore
or calm. Open-water trips get 0. Unlike `wind_ns`/`wind_ew` (one direction for the whole
fjord), this depends on each trip's coast, so the same wind can be onshore for one angler
and offshore for another.
