# Sea trout catch model - Isefjord

Predicting which weeks are hotspots for recreational sea trout fishing in Isefjord,
at the level of six zones, using catch reports from Fangstjournalen.

DTU course 25323 (Topics in Aquatic Science).
Authors: Tom L. Senst, Yoshua J. Kaempf. Supervisor: Christian Skov.

## Aim

Anglers usually choose when and where to fish from experience or word of mouth.
This project tests whether open environmental data combined with roughly 10 years
of Fangstjournalen catch reports can predict good fishing weeks.

## Approach

- **Spatial unit:** Isefjord is divided into 6 zones, because anglers often do not
  record precise catch locations.
- **Temporal unit:** week. The model predicts catch per trip for each week and zone.
- **Response:** catch per trip, harmonised from batch entries (several fish),
  individual entries (one record per fish) and blank trips (no fish).
- **Effort:** trip duration, with outliers (e.g. recordings not stopped) handled.
- **Weekly covariates:** e.g. temperature, precipitation, wind.
- **Zone covariates:** e.g. eelgrass coverage and substrate composition (%).
- **Fishing pressure:** angler density (number of trips at a given time).
- Data treatment follows the standards of published studies based on Fangstjournalen data.

## Repository structure

    data/          local data only, NOT tracked by Git (see data/README.md)
    src/isefjord/  analysis code
      zones.py              zone definitions, assigning trips to zones
      catches.py            (empty placeholder)
      weekly_covariates.py  (empty placeholder)
      zone_covariates.py    eelgrass and substrate per zone
      preprocess_fangstjournalen.py, trip_input_adapter.py   Yoshua's data cleanup
      clean_trips.py        Yoshua's cleanup output -> one row per trip for the models
      weather_covariates.py DMI hourly weather averaged over each trip, season terms
      coast.py              coast direction per trip -> onshore/offshore wind
      regression.py         negative-binomial models (see docs/regression_explained.md)
      features.py           one row per trip: zone + zone habitat variables
      validation.py         (empty placeholder)
    notebooks/     exploratory notebooks (numbered, e.g. 01_explore_catches.ipynb)
    scripts/       scripts that run the pipeline end to end (run from the repo root)
      prepare_data.py       build zones/cells, fetch DMI weather, plot cells
      quick_spatial.py      spatial-only model: fit, 70/30 test, save aggregated tables
      quick_weather.py      weather-only model (DMI temp + wind): same steps, weather_*.csv
      quick_weather_season.py  season + temp anomaly + onshore wind, weather_season_*.csv
      final_model.py        FINAL model M3: season + temp anomaly + sparse vegetation, final_*.csv
    results/       aggregated figures and tables only
    docs/          project description, meeting notes, references
      modules_explained.md     pipeline overview + clean_trips / weather / coast functions
      regression_explained.md  the statistical model, model sets, season terms
      results_evaluation.md    evaluation of all model runs incl. the final model
      progress/                work log per day

## Setup

    git clone https://github.com/TomSe71/seatrout-catch-model.git
    cd seatrout-catch-model
    conda env create -f environment.yml
    conda activate isefjord
    pip install -e .
    nbstripout --install

`pip install -e .` installs the `isefjord` package from `src/` in editable mode, so
scripts and notebooks can `import isefjord...` and code changes apply immediately.
`nbstripout --install` must be run once on every computer. It removes notebook
outputs on commit, so that data never ends up in the repository.

## Data confidentiality

The Fangstjournalen data is confidential. It is stored only within the project group,
is never committed to this repository or shared with anyone else, and only
aggregated results are presented. See data/README.md.

## Working together

- Work on short-lived branches (e.g. `catch-harmonisation`) and merge into `main`.
- Run `git status` before every commit and check that no data files are listed.
