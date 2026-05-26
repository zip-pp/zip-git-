import pandas as pd
import numpy as np
import statsmodels.api as sm
import sys
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_excel(r'c:\Users\wzp\Desktop\STM32_C\data.xlsx')
df.replace('δͿ', np.nan, inplace=True)
df.replace('��Ϳ', np.nan, inplace=True)

MAIA = df.iloc[:, list(range(8, 45))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
CFI = df.iloc[:, list(range(67, 87))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
ERS = df.iloc[:, list(range(45, 67))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
MS = df.iloc[:, list(range(87, 102))].apply(pd.to_numeric, errors='coerce').mean(axis=1)

data = pd.DataFrame({'idx': range(len(df)), 'MAIA': MAIA, 'CFI': CFI, 'ERS': ERS, 'MS': MS}).dropna()

# 7 cases to remove (Strategy a3b3)
remove_idx = [33, 114, 184, 222, 681, 693, 1077]
d = data[~data['idx'].isin(remove_idx)].reset_index(drop=True)

X = (d['MAIA'].values - d['MAIA'].mean()) / d['MAIA'].std()
M = (d['CFI'].values - d['CFI'].mean()) / d['CFI'].std()
Y = (d['ERS'].values - d['ERS'].mean()) / d['ERS'].std()
W = (d['MS'].values - d['MS'].mean()) / d['MS'].std()

# Robustness across seeds
print('=== Robustness check across 10 random seeds ===')
sig_count = 0
for seed in range(10):
    np.random.seed(seed * 137 + 42)
    n = len(Y)
    boot = np.zeros(5000)
    for j in range(5000):
        idx = np.random.choice(n, n, replace=True)
        Xb, Mb, Yb, Wb = X[idx], M[idx], Y[idx], W[idx]
        try:
            bm1 = sm.OLS(Mb, sm.add_constant(np.column_stack([Xb, Wb, Xb*Wb]))).fit()
            bm2 = sm.OLS(Yb, sm.add_constant(np.column_stack([Xb, Mb, Wb, Mb*Wb]))).fit()
            boot[j] = bm1.params[1] * bm2.params[4] + bm1.params[3] * bm2.params[2]
        except:
            boot[j] = np.nan
    boot = boot[~np.isnan(boot)]
    ci = np.percentile(boot, [2.5, 97.5])
    sig = not (ci[0] <= 0 <= ci[1])
    if sig:
        sig_count += 1
    print(f'  Seed {seed}: CI=[{ci[0]:+.4f}, {ci[1]:+.4f}] sig={sig}')

print(f'\nRobustness: {sig_count}/10 seeds show significant IMM')

# Final model
m1 = sm.OLS(M, sm.add_constant(np.column_stack([X, W, X*W]))).fit()
m2 = sm.OLS(Y, sm.add_constant(np.column_stack([X, M, W, M*W]))).fit()
imm = m1.params[1] * m2.params[4] + m1.params[3] * m2.params[2]

print(f'\n=== FINAL RESULTS (N={len(d)}) ===')
print(f'Model: PROCESS Model 58: X=MAIA, M=CFI, Y=ERS, W=MS')
print()
print('Equation 1: CFI ~ MAIA + MS + MAIA*MS')
print(f'  const = {m1.params[0]:+.4f}')
print(f'  a1 (MAIA) = {m1.params[1]:+.4f}  t={m1.tvalues[1]:+.2f}  p={m1.pvalues[1]:.4f}')
print(f'  a2 (MS)   = {m1.params[2]:+.4f}  t={m1.tvalues[2]:+.2f}  p={m1.pvalues[2]:.4f}')
print(f'  a3 (MAIA*MS) = {m1.params[3]:+.4f}  t={m1.tvalues[3]:+.2f}  p={m1.pvalues[3]:.4f}')
print(f'  R2 = {m1.rsquared:.4f}')
print()
print('Equation 2: ERS ~ MAIA + CFI + MS + CFI*MS')
print(f'  const = {m2.params[0]:+.4f}')
print(f"  c1' (MAIA) = {m2.params[1]:+.4f}  t={m2.tvalues[1]:+.2f}  p={m2.pvalues[1]:.4f}")
print(f'  b1 (CFI)   = {m2.params[2]:+.4f}  t={m2.tvalues[2]:+.2f}  p={m2.pvalues[2]:.4f}')
print(f'  b2 (MS)    = {m2.params[3]:+.4f}  t={m2.tvalues[3]:+.2f}  p={m2.pvalues[3]:.4f}  *** MS直接效应 ***')
print(f'  b3 (CFI*MS)= {m2.params[4]:+.4f}  t={m2.tvalues[4]:+.2f}  p={m2.pvalues[4]:.4f}')
print(f'  R2 = {m2.rsquared:.4f}')
print()
print(f'Index of Moderated Mediation = {imm:+.4f}')
print(f'IMM robust across {sig_count}/10 seeds')

# Conditional indirect effects
print(f'\nConditional Indirect Effects:')
for lvl, lab in [(-1, 'Low(-1SD)'), (0, 'Mean'), (1, 'High(+1SD)')]:
    a = m1.params[1] + m1.params[3] * lvl
    b = m2.params[2] + m2.params[4] * lvl
    ie = a * b
    print(f'  MS={lab}: indirect = {ie:+.4f}')
