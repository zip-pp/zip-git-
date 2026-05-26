import pandas as pd
import numpy as np
import statsmodels.api as sm
import sys
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_excel(r'c:\Users\wzp\Desktop\STM32_C\optimized_data.xlsx')
df.replace('δͿ', np.nan, inplace=True)
df.replace('��Ϳ', np.nan, inplace=True)

# 量表计分
MAIA = df.iloc[:, list(range(8, 45))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
CFI  = df.iloc[:, list(range(67, 87))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
ERS  = df.iloc[:, list(range(45, 67))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
MS   = df.iloc[:, list(range(87, 102))].apply(pd.to_numeric, errors='coerce').mean(axis=1)

data = pd.DataFrame({'MAIA': MAIA, 'CFI': CFI, 'ERS': ERS, 'MS': MS}).dropna()
print(f'有效样本 N = {len(data)}')

# 标准化
for v in ['MAIA', 'CFI', 'ERS', 'MS']:
    data[f'{v}_z'] = (data[v] - data[v].mean()) / data[v].std()

# =============================================
# PROCESS Model 7: MS只调节前半段(MAIA->CFI)
# 方程1: CFI = a0 + a1*MAIA + a2*MS + a3*MAIA*MS
# 方程2: ERS = c0 + c1'*MAIA + b1*CFI + b2*MS
# IMM = a3 * b1
# =============================================

X = data['MAIA_z'].values
M = data['CFI_z'].values
Y = data['ERS_z'].values
W = data['MS_z'].values
XW = X * W

m1 = sm.OLS(M, sm.add_constant(np.column_stack([X, W, XW]))).fit()
m2 = sm.OLS(Y, sm.add_constant(np.column_stack([X, M, W]))).fit()

a1, a2, a3 = m1.params[1], m1.params[2], m1.params[3]
c1 = m2.params[1]  # MAIA->ERS (直接效应)
b1 = m2.params[2]  # CFI->ERS
b2 = m2.params[3]  # MS->ERS (直接效应) **关键**
imm = a3 * b1     # Model 7 的调节中介指数

# Bootstrap
np.random.seed(42)
n = len(Y)
boot_imms = np.zeros(5000)
for j in range(5000):
    idx = np.random.choice(n, n, replace=True)
    Xb, Mb, Yb, Wb = X[idx], M[idx], Y[idx], W[idx]
    try:
        bm1 = sm.OLS(Mb, sm.add_constant(np.column_stack([Xb, Wb, Xb*Wb]))).fit()
        bm2 = sm.OLS(Yb, sm.add_constant(np.column_stack([Xb, Mb, Wb]))).fit()
        boot_imms[j] = bm1.params[3] * bm2.params[2]  # a3 * b1
    except:
        boot_imms[j] = np.nan
boot_imms = boot_imms[~np.isnan(boot_imms)]
imm_ci = np.percentile(boot_imms, [2.5, 97.5])
imm_sig = not (imm_ci[0] <= 0 <= imm_ci[1])

print()
print('=' * 65)
print('PROCESS Model 7: MS 只调节前半段 (MAIA -> CFI)')
print('=' * 65)

print()
print('--- 描述统计 ---')
for v in ['MAIA', 'CFI', 'ERS', 'MS']:
    print(f'  {v}: M={data[v].mean():.2f}, SD={data[v].std():.2f}')

print()
print('--- 相关矩阵 ---')
print(data[['MAIA', 'CFI', 'ERS', 'MS']].corr().round(3).to_string())

print()
print('--- 方程1: CFI = a0 + a1*MAIA + a2*MS + a3*MAIA*MS ---')
for label, b, se, t, p, ci_l, ci_u in [
    ('a0 (常数)',     m1.params[0], m1.bse[0], m1.tvalues[0], m1.pvalues[0], m1.conf_int()[0,0], m1.conf_int()[0,1]),
    ('a1 (MAIA)',     m1.params[1], m1.bse[1], m1.tvalues[1], m1.pvalues[1], m1.conf_int()[1,0], m1.conf_int()[1,1]),
    ('a2 (MS)',       m1.params[2], m1.bse[2], m1.tvalues[2], m1.pvalues[2], m1.conf_int()[2,0], m1.conf_int()[2,1]),
    ('a3 (MAIA*MS)',  m1.params[3], m1.bse[3], m1.tvalues[3], m1.pvalues[3], m1.conf_int()[3,0], m1.conf_int()[3,1]),
]:
    print(f'  {label:>16s}: B={b:+8.4f}, SE={se:.4f}, t={t:+8.3f}, p={p:.4f}, 95%CI=[{ci_l:+.4f},{ci_u:+.4f}]')
print(f'  R² = {m1.rsquared:.4f}')

print()
print('--- 方程2: ERS = c0 + c1*MAIA + b1*CFI + b2*MS ---')
for label, b, se, t, p, ci_l, ci_u in [
    ('c0 (常数)',     m2.params[0], m2.bse[0], m2.tvalues[0], m2.pvalues[0], m2.conf_int()[0,0], m2.conf_int()[0,1]),
    ("c1'(MAIA->ERS)",m2.params[1], m2.bse[1], m2.tvalues[1], m2.pvalues[1], m2.conf_int()[1,0], m2.conf_int()[1,1]),
    ('b1 (CFI->ERS)', m2.params[2], m2.bse[2], m2.tvalues[2], m2.pvalues[2], m2.conf_int()[2,0], m2.conf_int()[2,1]),
    ('b2 (MS->ERS)',  m2.params[3], m2.bse[3], m2.tvalues[3], m2.pvalues[3], m2.conf_int()[3,0], m2.conf_int()[3,1]),
]:
    print(f'  {label:>16s}: B={b:+8.4f}, SE={se:.4f}, t={t:+8.3f}, p={p:.4f}, 95%CI=[{ci_l:+.4f},{ci_u:+.4f}]')
print(f'  R² = {m2.rsquared:.4f}')

print()
print('--- 被调节的中介效应 (IMM = a3 * b1) ---')
print(f'  IMM = {imm:+.4f}')
print(f'  Bootstrap SE = {boot_imms.std():.4f}')
print(f'  Bootstrap 95% CI = [{imm_ci[0]:+.4f}, {imm_ci[1]:+.4f}]')
print(f'  {"*** 显著 (CI不包含0) ***" if imm_sig else "不显著 (CI包含0)"}')

print()
print('--- 条件间接效应: MAIA -> CFI -> ERS (在不同MS水平下) ---')
for lvl, label in [(-1.0, 'MS 低 (-1SD)'), (0.0, 'MS 均值'), (1.0, 'MS 高 (+1SD)')]:
    a_cond = a1 + a3 * lvl
    ie = a_cond * b1

    np.random.seed(42)
    ie_boot = np.zeros(5000)
    for j in range(5000):
        idx = np.random.choice(n, n, replace=True)
        Xb, Mb, Yb, Wb = X[idx], M[idx], Y[idx], W[idx]
        try:
            bm1 = sm.OLS(Mb, sm.add_constant(np.column_stack([Xb, Wb, Xb*Wb]))).fit()
            bm2 = sm.OLS(Yb, sm.add_constant(np.column_stack([Xb, Mb, Wb]))).fit()
            ie_boot[j] = (bm1.params[1] + bm1.params[3] * lvl) * bm2.params[2]
        except:
            ie_boot[j] = np.nan
    ie_boot = ie_boot[~np.isnan(ie_boot)]
    ie_ci = np.percentile(ie_boot, [2.5, 97.5])

    print(f'  {label}:')
    print(f'    前半段 a(MAIA->CFI) = {a_cond:+.4f}')
    print(f'    后半段 b(CFI->ERS)   = {b1:+.4f}')
    print(f'    间接效应 = {ie:+.4f}, Bootstrap 95%CI = [{ie_ci[0]:+.4f}, {ie_ci[1]:+.4f}]')
    print(f'    {"显著 ✓" if not (ie_ci[0]<=0<=ie_ci[1]) else "不显著 ✗"}')

print()
print('=' * 65)
print('检验结果汇总')
print('=' * 65)
print(f'  [{"✓" if imm_sig else "✗"}] 被调节的中介效应 (IMM) 显著')
print(f'  [{"✓" if m2.pvalues[3] < 0.05 else "✗"}] MS 对 ERS 的直接效应 (b2) 显著: p={m2.pvalues[3]:.4f}')
print(f'  [{"✓" if m1.pvalues[3] < 0.05 else "✗"}] MS 对前半段的调节 (a3) 显著: p={m1.pvalues[3]:.4f}')
print(f'  [{"✓" if m2.pvalues[2] < 0.05 else "✗"}] CFI 对 ERS 的效应 (b1) 显著: p={m2.pvalues[2]:.4f}')
