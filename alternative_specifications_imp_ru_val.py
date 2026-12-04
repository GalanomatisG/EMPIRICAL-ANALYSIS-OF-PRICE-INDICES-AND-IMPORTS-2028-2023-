"""
Alternative specifications for the value of imports from Russia (ΔIMP_RU_val)

Purpose:
  1. Re-estimate the AR(1) and AR(2) OLS models on the SAME sample.
  2. Estimate alternative specifications for residual autocorrelation:
       C. Feasible Generalised Least Squares (FGLS) with AR(1) errors,
          iterative Cochrane-Orcutt procedure.
       D. Regression with ARMA(1,0), ARMA(0,1) and ARMA(1,1) errors,
          estimated by maximum likelihood.
  3. For each specification (ΔIMP_RU_val in million USD): coefficients,
     joint test of the GPR lags, residual autocorrelation tests and
     conditional out-of-sample RMSE (2023).

Python warnings are NOT suppressed. Non-convergence of the maximum
likelihood estimates is also recorded in the results ("Converged" columns).

Results are saved to OUTPUT_FILE (Excel).
Run from the folder that contains DATA.xlsx.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

# =============================================================================
# 0. SETTINGS
# =============================================================================
DATA_FILE = "DATA.xlsx"
SHEET_NAME = "MASTER DATA SET"
OUTPUT_FILE = "results_IMP_RU_val.xlsx"

# Column names as they appear in DATA.xlsx (ΗΜΕΡΟΜΗΝΙΑ = date)
COL_DATE = "ΗΜΕΡΟΜΗΝΙΑ"
COL_Y = "IMP_RU_val ($)"
COL_GPR = "GPR"
COL_TTF = "TTF"
COL_BRENT = "BRENT"
COL_EURUSD = "EUR/USD"
COL_COVID = "COVID"  

N_OBS = 72                      # January 2018 to December 2023
SAMPLE_START = "2018-05-01"     # start of the common sample, same as the baseline models
TRAIN_END = "2022-12-31"        # estimation up to December 2022
TEST_START = "2023-01-01"       # evaluation January to December 2023
COVID_START, COVID_END = "2020-03-01", "2021-12-31"
Y_SCALE = 1e6                   # ΔIMP_RU_val expressed in million USD
HAC_LAGS = 3                    # Newey-West, as in the baseline models
BG_LAGS = 3                     # Breusch-Godfrey, as in the baseline models
LB_LAGS = [3, 6]                # Ljung-Box for specifications C and D
ARMA_ORDERS = [(1, 0), (0, 1), (1, 1)]   # error processes for specification D
ML_MAXITER = 1000               # maximum number of L-BFGS iterations

GPR_LAGS = ["GPR_1", "GPR_2", "GPR_3"]
CONTROLS = ["dTTF", "dBRENT", "dEURUSD", "COVID"]


# =============================================================================
# 1. LOADING AND TRANSFORMATIONS
# =============================================================================
def load_data():
    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)
    df[COL_DATE] = pd.to_datetime(df[COL_DATE])
    df = df.dropna(subset=[COL_DATE]).sort_values(COL_DATE)
    df = df.head(N_OBS).reset_index(drop=True)

    if COL_COVID in df.columns:
        covid = df[COL_COVID].astype(float)
        print(f"COVID: using column '{COL_COVID}' of the Excel file.")
    else:
        covid = df[COL_DATE].between(COVID_START, COVID_END).astype(float)
        print("COVID: built from the dates (March 2020 to December 2021).")

    data = pd.DataFrame(index=pd.DatetimeIndex(df[COL_DATE], name="date"))
    # I(1) series enter in first differences, GPR (I(0)) in levels
    data["dY"] = df[COL_Y].diff().values / Y_SCALE
    data["dY_1"] = data["dY"].shift(1)
    data["dY_2"] = data["dY"].shift(2)
    data["dTTF"] = df[COL_TTF].diff().values
    data["dBRENT"] = df[COL_BRENT].diff().values
    data["dEURUSD"] = df[COL_EURUSD].diff().values
    data["COVID"] = covid.values
    for k in (1, 2, 3):
        data[f"GPR_{k}"] = df[COL_GPR].shift(k).values

    # COMMON SAMPLE: keep only months where all variables of all
    # specifications exist, so that comparisons use exactly the same observations.
    data = data.dropna().loc[SAMPLE_START:]

    # Continuity check: the sample must consist of consecutive months.
    # A gap would distort the lags and the error models.
    months = data.index.year * 12 + data.index.month
    if not (np.diff(months) == 1).all():
        missing = data.index[1:][np.diff(months) != 1]
        raise ValueError("The common sample has gaps (missing values in the Excel file) "
                         f"before the months: {[f'{d:%m/%Y}' for d in missing]}")
    print(f"Common sample: {data.index[0]:%m/%Y} to {data.index[-1]:%m/%Y}, "
          f"N = {len(data)}")
    data.index.freq = "MS"      # monthly frequency (month start), required by SARIMAX
    return data


# =============================================================================
# 2. HELPER FUNCTIONS
# =============================================================================
def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def coef_table(params, pvalues, label):
    return pd.DataFrame({"Specification": label, "Variable": params.index,
                         "Coefficient": params.values, "p-value": pvalues.values})


def split(data):
    return data.loc[:TRAIN_END], data.loc[TEST_START:]


# -----------------------------------------------------------------------------
# A and B: OLS with autoregressive terms of ΔY (as in the baseline models)
# -----------------------------------------------------------------------------
def fit_ols(data, regressors, label):
    y, X = data["dY"], sm.add_constant(data[regressors])
    ols = sm.OLS(y, X).fit()                                    # for BG and DW
    hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    bg_lm, bg_p, _, _ = acorr_breusch_godfrey(ols, nlags=BG_LAGS)
    out = {"Specification": label, "N": int(ols.nobs), "Adj. R2": ols.rsquared_adj,
           "AIC": ols.aic, "BG LM": bg_lm, "BG p": bg_p,
           "Ljung-Box p (lag 3)": np.nan, "DW": durbin_watson(ols.resid)}

    if set(GPR_LAGS).issubset(regressors):
        f = hac.f_test(" = ".join(GPR_LAGS) + " = 0")
        out["GPR test (stat.)"] = float(np.squeeze(f.fvalue))
        out["GPR test (p)"] = float(np.squeeze(f.pvalue))
        out["GPR test type"] = "F (HAC)"

    # Conditional one-step prediction: controls and ΔY(t-1) known
    train, test = split(data)
    fit_tr = sm.OLS(train["dY"], sm.add_constant(train[regressors])).fit()
    pred = fit_tr.predict(sm.add_constant(test[regressors], has_constant="add"))
    out["RMSE 2023"] = rmse(test["dY"], pred)

    return out, coef_table(hac.params, hac.pvalues, label)


# -----------------------------------------------------------------------------
# C: FGLS with AR(1) errors, iterative Cochrane-Orcutt procedure
# -----------------------------------------------------------------------------
def fit_fgls(data, regressors, label):
    y, X = data["dY"], sm.add_constant(data[regressors])
    model = sm.GLSAR(y, X, rho=1)
    res = model.iterative_fit(maxiter=100)
    rho = float(model.rho[0])

    # Tests on the transformed residuals
    ols_w = sm.OLS(model.wendog, model.wexog).fit()
    bg_lm, bg_p, _, _ = acorr_breusch_godfrey(ols_w, nlags=BG_LAGS)
    lb = acorr_ljungbox(res.wresid, lags=[3], return_df=True)

    out = {"Specification": label, "N": int(res.nobs), "Adj. R2": np.nan,
           "AIC": np.nan, "BG LM": bg_lm, "BG p": bg_p,
           "Ljung-Box p (lag 3)": float(lb["lb_pvalue"].iloc[0]),
           "DW": durbin_watson(res.wresid), "rho (AR error)": rho}

    if set(GPR_LAGS).issubset(regressors):
        f = res.f_test(" = ".join(GPR_LAGS) + " = 0")
        out["GPR test (stat.)"] = float(np.squeeze(f.fvalue))
        out["GPR test (p)"] = float(np.squeeze(f.pvalue))
        out["GPR test type"] = "F (FGLS)"

    # One-step prediction with AR(1) correction:
    #   ŷ(t) = x(t)'b + rho * [y(t-1) - x(t-1)'b]
    train, _ = split(data)
    m_tr = sm.GLSAR(train["dY"], sm.add_constant(train[regressors]), rho=1)
    r_tr = m_tr.iterative_fit(maxiter=100)
    rho_tr = float(m_tr.rho[0])
    xb = sm.add_constant(data[regressors]).values @ r_tr.params.values
    u = data["dY"].values - xb
    pred = xb[1:] + rho_tr * u[:-1]
    pred = pd.Series(pred, index=data.index[1:]).loc[TEST_START:]
    out["RMSE 2023"] = rmse(data.loc[TEST_START:, "dY"], pred)

    return out, coef_table(res.params, res.pvalues, label)


# -----------------------------------------------------------------------------
# D: Regression with ARMA(p,q) errors, maximum likelihood
# -----------------------------------------------------------------------------
def fit_ml(endog, exog, order):
    """Maximum likelihood estimation with a convergence check.

    Returns the result and True/False for convergence. The estimate is
    treated as converged when the optimiser reports convergence AND no
    ConvergenceWarning was raised. Warnings are shown as usual.
    """
    p, q = order
    model = SARIMAX(endog, exog=exog, order=(p, 0, q))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = model.fit(disp=False, method="lbfgs", maxiter=ML_MAXITER)
    for w in caught:                                  # show the warnings again
        warnings.showwarning(w.message, w.category, w.filename, w.lineno)
    no_warning = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    converged = bool(res.mle_retvals.get("converged", False)) and no_warning
    return res, model, converged


def fit_arma_errors(data, regressors, order, label):
    p, q = order
    exog = sm.add_constant(data[regressors])
    res, _, conv_full = fit_ml(data["dY"], exog, order)

    lb = acorr_ljungbox(res.resid, lags=LB_LAGS, model_df=p + q, return_df=True)
    out = {"Specification": label, "N": int(res.nobs), "Adj. R2": np.nan,
           "AIC": res.aic, "BG LM": np.nan, "BG p": np.nan,
           "Ljung-Box p (lag 3)": float(lb["lb_pvalue"].iloc[0]),
           "Ljung-Box p (lag 6)": float(lb["lb_pvalue"].iloc[1]),
           "DW": durbin_watson(res.resid), "log-likelihood": res.llf,
           "Converged (full sample)": "Yes" if conv_full else "No"}
    ma = [v for k, v in res.params.items() if k.startswith("ma.")]
    out["MA coefficient"] = ma[0] if ma else np.nan

    if set(GPR_LAGS).issubset(regressors):
        w = res.wald_test(", ".join(f"{g} = 0" for g in GPR_LAGS), scalar=True)
        out["GPR test (stat.)"] = float(w.statistic)
        out["GPR test (p)"] = float(w.pvalue)
        out["GPR test type"] = "Wald χ²(3) (ML)"

    # One-step prediction: parameters from 2018 to 2022,
    # filtering over the whole sample, predictions for 2023
    train, _ = split(data)
    res_tr, _, conv_tr = fit_ml(train["dY"], sm.add_constant(train[regressors]), order)
    out["Converged (estimation to 2022)"] = "Yes" if conv_tr else "No"
    res_all = SARIMAX(data["dY"], exog=exog, order=(p, 0, q)).filter(res_tr.params)
    pred = res_all.predict(start=TEST_START, end=data.index[-1], dynamic=False)
    out["RMSE 2023"] = rmse(data.loc[TEST_START:, "dY"], pred)

    return out, coef_table(res.params, res.pvalues, label), res.llf


# =============================================================================
# 3. RUN
# =============================================================================
def main():
    data = load_data()
    summary, coefs = [], []

    # A and B: AR(1) and AR(2), on the same sample
    for ar_terms, name in [(["dY_1"], "AR(1)"), (["dY_1", "dY_2"], "AR(2)")]:
        for m, extra in [("M1", []), ("M2", GPR_LAGS)]:
            s, c = fit_ols(data, ar_terms + CONTROLS + extra, f"OLS {name} {m}")
            summary.append(s)
            coefs.append(c)

    # C: FGLS (Cochrane-Orcutt) with AR(1) errors
    for m, extra in [("M1", []), ("M2", GPR_LAGS)]:
        s, c = fit_fgls(data, CONTROLS + extra, f"FGLS AR(1) error {m}")
        summary.append(s)
        coefs.append(c)

    # D: ARMA(p,q) errors by ML, with a likelihood ratio test of M1 against M2
    for order in ARMA_ORDERS:
        tag = f"ARMA{order} error"
        s1, c1, llf1 = fit_arma_errors(data, CONTROLS, order, f"{tag} M1")
        s2, c2, llf2 = fit_arma_errors(data, CONTROLS + GPR_LAGS, order, f"{tag} M2")
        lr = 2 * (llf2 - llf1)
        s2["LR M2 vs M1 (stat.)"] = lr
        s2["LR M2 vs M1 (p)"] = float(stats.chi2.sf(lr, df=len(GPR_LAGS)))
        summary += [s1, s2]
        coefs += [c1, c2]

    summary = pd.DataFrame(summary)
    # RMSE change of M2 relative to M1 of the same specification
    summary["Family"] = summary["Specification"].str.rsplit(" ", n=1).str[0]
    rmse_m1 = summary[summary["Specification"].str.endswith("M1")].set_index("Family")["RMSE 2023"]
    summary["ΔRMSE M2 vs M1 (%)"] = np.where(
        summary["Specification"].str.endswith("M2"),
        100 * (summary["RMSE 2023"] / summary["Family"].map(rmse_m1) - 1), np.nan)
    summary = summary.drop(columns="Family")
    coefs = pd.concat(coefs, ignore_index=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
    print("\n" + "=" * 100)
    print("SUMMARY RESULTS (ΔIMP_RU_val in million USD, common sample)")
    print("=" * 100)
    print(summary.T.to_string(header=False))
    print("\n" + "=" * 100)
    print("COEFFICIENTS")
    print("=" * 100)
    print(coefs.to_string(index=False))

    with pd.ExcelWriter(OUTPUT_FILE) as xl:
        summary.to_excel(xl, sheet_name="Summary", index=False)
        coefs.to_excel(xl, sheet_name="Coefficients", index=False)
    print(f"\nResults saved to {OUTPUT_FILE}")

    # Convergence summary of the maximum likelihood estimates
    ml = summary[summary["Specification"].str.startswith("ARMA")]
    print("\nCONVERGENCE OF THE MAXIMUM LIKELIHOOD ESTIMATES")
    print(ml[["Specification", "Converged (full sample)", "Converged (estimation to 2022)",
              "MA coefficient"]].to_string(index=False))


if __name__ == "__main__":
    main()
