"""
Negative-binomial GLM for sea trout catch per trip - null vs. spatial models.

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


def check_collinearity(df: pd.DataFrame, cols: list[str]):
    """Print spatial variable pairs with |r| > 0.8 across the 6 zones.
    Such pairs cannot be separated by the model: drop one of them."""
    r = df.drop_duplicates("zone")[cols].corr()
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(r.loc[a, b]) > 0.8:
                print(f"  WARNING collinear across zones: {a} ~ {b} (r = {r.loc[a, b]:.2f})")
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


def fit_all(train: pd.DataFrame) -> dict:
    return {name: fit_nb(train, preds) for name, preds in MODELS.items()}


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


def rank_spatial_single(df: pd.DataFrame, null_res,
                        candidates: list[str] = SPATIAL_CANDIDATES) -> pd.DataFrame:
    """Fit catch ~ ONE zone variable at a time and rank by AIC.
    With 6 zones this is an association, not proof of cause."""
    rows = []
    for v in candidates:
        if v not in df or df[v].nunique() < 2:
            continue  # e.g. a substrate type absent from all zones
        d = df.assign(**{v: (df[v] - df[v].mean()) / df[v].std()})
        r = fit_nb(d, [v])
        rows.append({"variable": v, "AIC": r.aic, "dAIC_vs_null": r.aic - null_res.aic,
                     "IRR_per_SD": np.exp(r.params[v]), "p": r.pvalues[v]})
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)