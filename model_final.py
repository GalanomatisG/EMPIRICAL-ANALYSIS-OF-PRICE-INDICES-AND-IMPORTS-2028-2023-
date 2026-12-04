"""Baseline models M1 and M2, Granger causality and out-of-sample RMSE.

For each of the six dependent variables:
  M1: own lag + changes in TTF, Brent, EUR/USD + COVID dummy
  M2: M1 + GPR lags 1, 2 and 3
Both are estimated by OLS with HAC (Newey-West, maxlags = 3) standard errors.
The script reports the joint F-test of the GPR lags, the Breusch-Godfrey
test (3 lags), the Durbin-Watson statistic, bivariate Granger causality tests
(GPR -> Y, lags 1 to 3) and conditional one-step RMSE for 2023 (models
estimated on January 2018 to December 2022).
Python warnings are not suppressed.

Run from the folder that contains DATA.xlsx.
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson

# Column names are those of the DATA.xlsx sheet (ΗΜΕΡΟΜΗΝΙΑ = date,
# ΔΤΕ = import price index, ΔΤΠ = producer price index).
df = pd.read_excel('DATA.xlsx', sheet_name='MASTER DATA SET')
df['ΗΜΕΡΟΜΗΝΙΑ'] = pd.to_datetime(df['ΗΜΕΡΟΜΗΝΙΑ'])
df = df.dropna(subset=['ΗΜΕΡΟΜΗΝΙΑ']).head(72).reset_index(drop=True)

# First differences of the I(1) series
i1_vars = ['ΔΤΕ','ΔΤΠ','IMP_RU_val ($)','TTF','BRENT','EUR/USD']
for v in i1_vars:
    df[f'd_{v}'] = df[v].diff()

# GPR lags (GPR is I(0), so it enters in levels)
df['GPR_lag1'] = df['GPR'].shift(1)
df['GPR_lag2'] = df['GPR'].shift(2)
df['GPR_lag3'] = df['GPR'].shift(3)

df_model = df.dropna().reset_index(drop=True)

# Dependent variables: (column used, integration order, differenced?)
Y_map = {
    'ΔΤΕ':                 ('d_ΔΤΕ',              'I(1)', True),
    'ΔΤΠ':                 ('d_ΔΤΠ',              'I(1)', True),
    'IMP_RU_val ($)':      ('d_IMP_RU_val ($)',   'I(1)', True),
    'IMP_RU_vol (tonnes)': ('IMP_RU_vol (tonnes)','I(0)', False),
    'IMP_UA_val ($)':      ('IMP_UA_val ($)',      'I(0)', False),
    'IMP_UA_vol (tonnes)': ('IMP_UA_vol (tonnes)','I(0)', False),
}

controls  = ['d_TTF','d_BRENT','d_EUR/USD','COVID']
gpr_lags  = ['GPR_lag1','GPR_lag2','GPR_lag3']
results_summary = []

print('\n' + '='*72)
print('  REGRESSION M1 vs M2 (AR + HAC + COVID + Breusch-Godfrey)')
print('='*72)

for y_label, (y_col, order, is_diff) in Y_map.items():

    # Own lag: if Y is differenced, its lag is the lagged difference
    df_model[f'{y_col}_lag1'] = df_model[y_col].shift(1)
    df_m = df_model.dropna(subset=[f'{y_col}_lag1']).reset_index(drop=True)
    ar = [f'{y_col}_lag1']

    print(f"\n{'─'*72}")
    print(f"  Y = {y_label} ({order})")
    print(f"{'─'*72}")

    X1 = sm.add_constant(df_m[ar + controls])
    m1 = sm.OLS(df_m[y_col], X1).fit(cov_type='HAC', cov_kwds={'maxlags':3})

    X2 = sm.add_constant(df_m[ar + controls + gpr_lags])
    m2 = sm.OLS(df_m[y_col], X2).fit(cov_type='HAC', cov_kwds={'maxlags':3})

    # Joint F-test of the three GPR lags
    r = np.zeros((3, len(m2.params)))
    for j, lag in enumerate(gpr_lags):
        r[j, list(m2.params.index).index(lag)] = 1
    ft = m2.f_test(r)
    f_stat = float(ft.statistic)
    f_pval = float(ft.pvalue)

    # Breusch-Godfrey test (valid with a lagged dependent variable)
    bg_m2 = acorr_breusch_godfrey(m2.model.fit(), nlags=3)
    bg_stat = bg_m2[0]
    bg_pval = bg_m2[1]

    dw2 = durbin_watson(m2.resid)

    print(f"\n  M1  R²={m1.rsquared:.4f}  Adj.R²={m1.rsquared_adj:.4f}")
    print(f"  M2  R²={m2.rsquared:.4f}  Adj.R²={m2.rsquared_adj:.4f}")
    print(f"  ΔR²= {m2.rsquared-m1.rsquared:+.4f}")
    print(f"  F-test GPR: F={f_stat:.4f}  p={f_pval:.4f}  "
          + ("***" if f_pval<0.01 else "**" if f_pval<0.05 else "*" if f_pval<0.10 else "n.s."))
    print(f"  Breusch-Godfrey (lag=3): LM={bg_stat:.4f}  p={bg_pval:.4f}  "
          + ("Autocorrelation" if bg_pval<0.05 else "OK"))
    print(f"  Durbin-Watson : {dw2:.3f}")

    print("\n  M2 coefficients:")
    print(f"  {'Variable':<30} {'b':>14} {'p':>8}  Sig.")
    print(f"  {'-'*58}")
    for var in m2.params.index:
        b = m2.params[var]
        p = m2.pvalues[var]
        s = "***" if p<0.01 else "**" if p<0.05 else "*" if p<0.1 else ""
        print(f"  {var:<30} {b:>14.4f} {p:>8.4f}  {s}")

    results_summary.append({
        'Y': y_label, 'order': order,
        'R2_M1': m1.rsquared, 'AdjR2_M1': m1.rsquared_adj,
        'R2_M2': m2.rsquared, 'AdjR2_M2': m2.rsquared_adj,
        'dR2': m2.rsquared-m1.rsquared,
        'F_pval': f_pval, 'BG_pval': bg_pval, 'DW': dw2,
    })

# OUT-OF-SAMPLE: estimation January 2018 to December 2022, evaluation 2023
print('\n' + '='*72)
print('  OUT-OF-SAMPLE RMSE (estimation: Jan 2018 to Dec 2022 | evaluation: 2023)')
print('  (Conditional prediction: control variables known at time t)')
print('='*72)
print(f"  {'Variable':<22} {'RMSE M1':>12} {'RMSE M2':>12}  Improvement?")
print(f"  {'-'*60}")

for y_label, (y_col, order, is_diff) in Y_map.items():
    df_model[f'{y_col}_lag1'] = df_model[y_col].shift(1)
    df_m = df_model.dropna(subset=[f'{y_col}_lag1']).reset_index(drop=True)
    ar = [f'{y_col}_lag1']

    # The last 12 months (January to December 2023) form the test set
    train = df_m.iloc[:-12]
    test  = df_m.iloc[-12:]

    if len(test) < 3:
        continue

    try:
        X1_tr = sm.add_constant(train[ar+controls], has_constant='add')
        X1_te = sm.add_constant(test[ar+controls],  has_constant='add')
        m1_tr = sm.OLS(train[y_col], X1_tr).fit()
        rmse1 = np.sqrt(np.mean((test[y_col] - m1_tr.predict(X1_te))**2))

        X2_tr = sm.add_constant(train[ar+controls+gpr_lags], has_constant='add')
        X2_te = sm.add_constant(test[ar+controls+gpr_lags],  has_constant='add')
        m2_tr = sm.OLS(train[y_col], X2_tr).fit()
        rmse2 = np.sqrt(np.mean((test[y_col] - m2_tr.predict(X2_te))**2))

        better = "Yes" if rmse2 < rmse1 else "No"
        print(f"  {y_label:<22} {rmse1:>12.2f} {rmse2:>12.2f}  {better}")
    except Exception as e:
        print(f"  {y_label:<22} Error: {e}")

# GRANGER CAUSALITY
print('\n' + '='*72)
print('  GRANGER CAUSALITY (GPR → Y, max lag=3)')
print('='*72)

for y_label, (y_col, order, is_diff) in Y_map.items():
    data_g = df_model[['GPR', y_col]].dropna()
    try:
        gc = grangercausalitytests(data_g[[y_col,'GPR']], maxlag=3)
        print(f"\n  GPR → {y_label} ({order})")
        print(f"  {'Lag':>4}  {'F-stat':>8}  {'p-value':>8}  Sig.")
        print(f"  {'-'*36}")
        for lag in [1,2,3]:
            f = gc[lag][0]['ssr_ftest'][0]
            p = gc[lag][0]['ssr_ftest'][1]
            s = "***" if p<0.01 else "**" if p<0.05 else "*" if p<0.1 else ""
            print(f"  {lag:>4}  {f:>8.4f}  {p:>8.4f}  {s}")
    except Exception as e:
        print(f"  {y_label}: {e}")

# SUMMARY
print('\n' + '='*72)
print('  SUMMARY')
print('='*72)
print(f"  {'Y':<22} {'R²M1':>6} {'R²M2':>6} {'ΔR²':>7} {'AdjR²M2':>8} {'F-p':>7} {'BG-p':>7}")
print(f"  {'-'*68}")
for r in results_summary:
    print(f"  {r['Y']:<22} {r['R2_M1']:>6.4f} {r['R2_M2']:>6.4f} "
          f"{r['dR2']:>+7.4f} {r['AdjR2_M2']:>8.4f} {r['F_pval']:>7.4f} {r['BG_pval']:>7.4f}")

print("\n*** p<0.01  ** p<0.05  * p<0.1")
print("Done.")
