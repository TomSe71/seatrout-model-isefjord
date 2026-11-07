"""
Negative-binomial GLM for sea trout catch per trip - null vs. spatial / weather models.

    n_seatrout_i ~ NegBin(mu_i, alpha)
    log(mu_i)    = log(duration_h_i) + b0 + b1*x1_i + ... + bk*xk_i

* The log(duration) OFFSET (statsmodels: exposure=duration_h) makes this a
  model of catch per hour = CPUE, so long trips are not "better" by default.
* Negative binomial instead of Poisson because catches are over-dispersed
  (many blank trips, a few trips with many fish). alpha is estimated;
  alpha -> 0 would mean Poisson is enough.
* Predictors are z-standardised, so exp(coef) = IRR ("incidence rate
  ratio") = multiplicative change in catch rate per +1 SD -> comparable.
* P(at least one sea trout) = 1 - (1 + alpha*mu)^(-1/alpha), used for AUC.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from isefjord.weather_covariates import WEATHER, SEASON, WEATHER_SEASON

RESPONSE = "n_seatrout"
EXPOSURE = "duration_h"

# Max 2 spatial variables: only 6 zones -> only 6 distinct values per variable.
SPATIAL = ["veg_total_pct", "sub_hard_pct"]

# All single zone variables, for the one-at-a-time ranking
SPATIAL_CANDIDATES = ["veg_sand_pct", "veg_sparse_pct", "veg_dense_pct", "veg_total_pct",
                      "sub_mud_pct", "sub_sand_pct", "sub_muddy_sand_pct",
                      "sub_mixed_sediment_pct", "sub_coarse_sediment_pct",
                      "sub_rock_pct", "sub_hard_pct"]

MODELS = {
    "M0_null": [],             # same catch rate per hour everywhere (baseline)
    "M1_spatial": SPATIAL,     # vegetation + substrate of the zone
    "M1b_zone": ["C(zone)"],   # zone as a category: ceiling for ANY spatial model
}

# Weather model (scripts/quick_weather.py). WEATHER = temp_mean, wind_speed_mean,
# wind_ns, wind_ew: mean over the trip hours, one station for all of Isefjord.
WEATHER_MODELS = {
    "M0_null": [],             # same catch rate per hour always (baseline)
    "M2_weather": WEATHER,     # air temperature + wind speed + wind direction
}

# Weather model with season (scripts/quick_weather_season.py).
# M2s: season alone. M2b: season + weather. M2b vs M2s = what weather adds BEYOND season.
WEATHER_SEASON_MODELS = {
    "M0_null": [],
    "M2s_season": SEASON,                  # 2 yearly harmonics (spring + autumn peaks)
    "M2b_weather_season": WEATHER_SEASON,  # + temp anomaly, wind speed, onshore wind
}


def check_collinearity(df: pd.DataFrame, cols: list[str], by_zone: bool = True):
    """Print variable pairs with |r| > 0.8. Such pairs cannot be separated by
    the model: drop one of them. by_zone=True: correlate across the 6 zones
    (spatial variables, one value per zone); False: across all trips (weather)."""
    r = (df.drop_duplicates("zone") if by_zone else df)[cols].corr()
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(r.loc[a, b]) > 0.8:
                print(f"  WARNING collinear: {a} ~ {b} (r = {r.loc[a, b]:.2f})")
    return r


def standardize(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]):
    """z-score with TRAINING mean/sd only (no information leak from test)."""
    train, test = train.copy(), test.copy()
    for c in cols:
        mu, sd = train[c].mean(), train[c].std()
        sd = sd if sd > 0 else 1.0
        train[c] = (train[c] - mu) / sd
        test[c] = (test[c] - mu) / sd
    return train, test


def fit_nb(train: pd.DataFrame, predictors: list[str]):
    rhs = " + ".join(predictors) if predictors else "1"
    model = smf.negativebinomial(f"{RESPONSE} ~ {rhs}", data=train,
                                 exposure=train[EXPOSURE])
    return model.fit(disp=0, maxiter=500)


def fit_all(train: pd.DataFrame, models: dict = MODELS) -> dict:
    return {name: fit_nb(train, preds) for name, preds in models.items()}


def predict(res, df: pd.DataFrame) -> pd.DataFrame:
    """Expected catch (mu), expected CPUE, and P(>=1 sea trout) per trip."""
    mu = np.asarray(res.predict(df, exposure=df[EXPOSURE]))
    alpha = res.params["alpha"]
    return pd.DataFrame({
        "mu": mu,
        "cpue_pred": mu / df[EXPOSURE].to_numpy(),
        "p_catch": 1 - (1 + alpha * mu) ** (-1 / alpha),
    }, index=df.index)


def compare_models(fits: dict) -> pd.DataFrame:
    """AIC, McFadden pseudo-R2 and likelihood-ratio test vs. the null model."""
    null = fits["M0_null"]
    rows = []
    for name, r in fits.items():
        lr = 2 * (r.llf - null.llf)
        df_diff = r.df_model - null.df_model
        rows.append({
            "model": name,
            "n_params": int(r.df_model + 2),  # + intercept + alpha
            "logLik": r.llf,
            "AIC": r.aic,
            "dAIC_vs_null": r.aic - null.aic,
            "pseudo_R2": 1 - r.llf / null.llf,
            "LR_vs_null": lr,
            "p_vs_null": stats.chi2.sf(lr, df_diff) if df_diff > 0 else np.nan,
            "alpha": r.params["alpha"],
        })
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


# Final model (scripts/final_model.py): the strongest variables of M1, M2s/M2b combined.
# Zone variable of the final model. sub_sand_pct (2nd best alone) was dropped: in M3 next to
# veg_sparse_pct it had no effect (IRR 0.98, p = 0.68). It is still fitted as a check (M3_sand).
SPATIAL_M3 = ["veg_sparse_pct"]
TIME_M3 = SEASON + ["temp_anom"]                  # season curve + warmer/colder than usual


def final_models(spatial: list[str] = SPATIAL_M3) -> dict:
    """Model set for the final model. Each step adds one block, so nested LR tests show
    what every block contributes. The last three are checks around M3_final."""
    return {
        "M0_null": [],
        "M2s_season": SEASON,
        "M2t_season_temp": TIME_M3,
        "M3_final": TIME_M3 + spatial,                        # THE final model
        "M3_sand": TIME_M3 + spatial + ["sub_sand_pct"],      # check: does sand add anything?
        "M3_onshore": TIME_M3 + spatial + ["onshore_ms"],     # research-question check
        "M3_zone": TIME_M3 + ["C(zone)"],                     # ceiling for any zone variables
    }


def season_curve(res, terms: list[str] = SEASON, n_points: int = 12) -> pd.DataFrame:
    """Relative catch rate over the year from the fitted (UNstandardised) season terms.
    rel_rate = exp(season part at that time) / its geometric mean over the year:
    1.30 = 30 % above an average time of year, 0.70 = 30 % below. Other variables held fixed."""
    f = (np.arange(n_points) + 0.5) / n_points            # middle of each month
    cols = {"season_sin1": np.sin(2 * np.pi * f), "season_cos1": np.cos(2 * np.pi * f),
            "season_sin2": np.sin(4 * np.pi * f), "season_cos2": np.cos(4 * np.pi * f)}
    g = sum(res.params[c] * cols[c] for c in terms)
    return pd.DataFrame({"month": np.arange(1, n_points + 1),
                         "rel_rate": np.exp(g - g.mean())})


def lr_test(small, big) -> dict:
    """Likelihood-ratio test between two NESTED models (big = small + extra predictors).
    Small p -> the extra predictors improve the fit."""
    lr = 2 * (big.llf - small.llf)
    df_diff = big.df_model - small.df_model
    return {"LR": lr, "df": int(df_diff), "p": stats.chi2.sf(lr, df_diff),
            "dAIC": big.aic - small.aic}


def coef_table(res) -> pd.DataFrame:
    """IRR = exp(coef) with 95% CI. IRR 1.20 -> +20% catch rate per +1 SD."""
    ci = res.conf_int()
    t = pd.DataFrame({
        "coef": res.params,
        "IRR": np.exp(res.params),
        "IRR_low": np.exp(ci[0]),
        "IRR_high": np.exp(ci[1]),
        "p": res.pvalues,
    }).drop(index=["Intercept", "alpha"], errors="ignore")
    return t.reindex(t["coef"].abs().sort_values(ascending=False).index)


def rank_single(df: pd.DataFrame, null_res,
                candidates: list[str] = SPATIAL_CANDIDATES) -> pd.DataFrame:
    """Fit catch ~ ONE variable at a time and rank by AIC.
    For zone variables (only 6 zones) this is an association, not proof of cause."""
    rows = []
    for v in candidates:
        if v not in df or df[v].nunique() < 2:
            continue  # e.g. a substrate type absent from all zones
        d = df.assign(**{v: (df[v] - df[v].mean()) / df[v].std()})
        r = fit_nb(d, [v])
        rows.append({"variable": v, "AIC": r.aic, "dAIC_vs_null": r.aic - null_res.aic,
                     "IRR_per_SD": np.exp(r.params[v]), "p": r.pvalues[v]})
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


rank_spatial_single = rank_single  # old name, kept so older code still works
