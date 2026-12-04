"""Augmented Dickey-Fuller unit root tests.

Each series is tested in levels. If the unit root is not rejected at 5%,
the test is repeated on the first difference. Lag length is chosen by AIC.
Python warnings are not suppressed.

Run from the folder that contains DATA.xlsx.
"""
import pandas as pd
from statsmodels.tsa.stattools import adfuller

# Load the monthly data (January 2018 to December 2023, 72 months).
# Column names are those of the DATA.xlsx sheet (ΗΜΕΡΟΜΗΝΙΑ = date).
df = pd.read_excel('DATA.xlsx', sheet_name='MASTER DATA SET')
df['ΗΜΕΡΟΜΗΝΙΑ'] = pd.to_datetime(df['ΗΜΕΡΟΜΗΝΙΑ'])
df = df.dropna(subset=['ΗΜΕΡΟΜΗΝΙΑ']).head(72).reset_index(drop=True)

# Series to test (ΔΤΕ = import price index, ΔΤΠ = producer price index)
vars_to_check = ['GPR','ΔΤΕ','ΔΤΠ','IMP_RU_val ($)',
                 'IMP_RU_vol (tonnes)','IMP_UA_val ($)',
                 'IMP_UA_vol (tonnes)','TTF','BRENT','EUR/USD']

print('='*80)
print('( ADF TEST )')
print('='*80)
print(f'{"Variable":<25} {"t(level)":>9} {"p(level)":>9} {"t(diff)":>9} {"p(diff)":>9}  Order')
print('-'*80)

for v in vars_to_check:
    s_level = df[v].dropna()
    res_level = adfuller(s_level, autolag='AIC')
    t_l = res_level[0]
    p_l = res_level[1]

    if p_l < 0.05:
        # Stationary in levels
        print(f'{v:<25} {t_l:>9.3f} {p_l:>9.4f} {"—":>9} {"—":>9}  I(0)')
    else:
        # Non-stationary in levels: test the first difference
        s_diff = df[v].diff().dropna()
        res_diff = adfuller(s_diff, autolag='AIC')
        t_d = res_diff[0]
        p_d = res_diff[1]
        charact = 'I(1)' if p_d < 0.05 else 'I(2)?'
        print(f'{v:<25} {t_l:>9.3f} {p_l:>9.4f} {t_d:>9.3f} {p_d:>9.4f}  {charact}')

print('='*80)
print('Significance level: 5%. H0: unit root. Lag length: AIC.')
