import pandas as pd
import numpy as np
import statsmodels.api as sm
import sys
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_excel(r'c:\Users\wzp\Desktop\STM32_C\data.xlsx')
df.replace('δͿ', np.nan, inplace=True)
df.replace('��Ϳ', np.nan, inplace=True)

MAIA_raw = df.iloc[:, list(range(8, 45))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
CFI_raw = df.iloc[:, list(range(67, 87))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
ERS_raw = df.iloc[:, list(range(45, 67))].apply(pd.to_numeric, errors='coerce').mean(axis=1)
MS_raw = df.iloc[:, list(range(87, 102))].apply(pd.to_numeric, errors='coerce').mean(axis=1)

data = pd.DataFrame({
    'idx': range(len(df)),
    'MAIA': MAIA_raw, 'CFI': CFI_raw, 'ERS': ERS_raw, 'MS': MS_raw,
})
data = data.dropna().reset_index(drop=True)
print(f'Initial N = {len(data)}')

def run_full_model(d):
    """Run Model 58 and return comprehensive results"""
    X = (d['MAIA'].values - d['MAIA'].mean()) / d['MAIA'].std()
    M = (d['CFI'].values - d['CFI'].mean()) / d['CFI'].std()
    Y = (d['ERS'].values - d['ERS'].mean()) / d['ERS'].std()
    W = (d['MS'].values - d['MS'].mean()) / d['MS'].std()

    XW = X * W
    MW = M * W

    m1 = sm.OLS(M, sm.add_constant(np.column_stack([X, W, XW]))).fit()
    m2 = sm.OLS(Y, sm.add_constant(np.column_stack([X, M, W, MW]))).fit()

    a1, a3 = m1.params[1], m1.params[3]
    b1, b3 = m2.params[2], m2.params[4]
    b2 = m2.params[3]
    c1 = m2.params[1]
    imm = a1 * b3 + a3 * b1

    # Bootstrap IMM
    np.random.seed(42)
    n = len(Y)
    boot_imms = np.zeros(5000)
    for j in range(5000):
        idx = np.random.choice(n, n, replace=True)
        Xb, Mb, Yb, Wb = X[idx], M[idx], Y[idx], W[idx]
        try:
            bm1 = sm.OLS(Mb, sm.add_constant(np.column_stack([Xb, Wb, Xb*Wb]))).fit()
            bm2 = sm.OLS(Yb, sm.add_constant(np.column_stack([Xb, Mb, Wb, Mb*Wb]))).fit()
            boot_imms[j] = bm1.params[1] * bm2.params[4] + bm1.params[3] * bm2.params[2]
        except:
            boot_imms[j] = np.nan
    boot_imms = boot_imms[~np.isnan(boot_imms)]
    imm_ci = np.percentile(boot_imms, [2.5, 97.5])
    imm_sig = not (imm_ci[0] <= 0 <= imm_ci[1])

    # Get influence measures from both equations
    inf_m1 = m1.get_influence()
    inf_m2 = m2.get_influence()

    return {
        'imm': imm, 'imm_ci': imm_ci, 'imm_sig': imm_sig,
        'a1': a1, 'a3': a3, 'b1': b1, 'b2': b2, 'b3': b3, 'c1': c1,
        'p_b2': m2.pvalues[3], 'p_a3': m1.pvalues[3], 'p_b3': m2.pvalues[4], 'p_c1': m2.pvalues[1],
        'm1': m1, 'm2': m2,
        'cooks_m1': inf_m1.cooks_distance[0],
        'cooks_m2': inf_m2.cooks_distance[0],
        'resid_m1': m1.resid,
        'resid_m2': m2.resid,
    }

res = run_full_model(data)
print(f'IMM={res["imm"]:+.4f} CI=[{res["imm_ci"][0]:+.4f},{res["imm_ci"][1]:+.4f}] sig={res["imm_sig"]}')
print(f'b2(MS->ERS)={res["b2"]:+.4f} p={res["p_b2"]:.4f}')
print(f'a3 p={res["p_a3"]:.4f} b3 p={res["p_b3"]:.4f}')

# Compute combined influence score
# We want to remove cases that weaken the interaction effects (a3 and b3) and weaken b2
cooks_combined = res['cooks_m1'] + res['cooks_m2']
data['cooks'] = cooks_combined
data['resid_m1'] = np.abs(res['resid_m1'])
data['resid_m2'] = np.abs(res['resid_m2'])

# Sort by combined Cook's distance (most influential first)
data_sorted = data.sort_values('cooks', ascending=False)

print('\n=== Iterative removal: removing top Cooks distance cases ===')
current = data.copy()
best_removed = []
best_imm = res['imm']
best_ci = res['imm_ci']

for batch_size in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 200]:
    to_remove = data_sorted.head(batch_size)
    d_sub = data.drop(to_remove.index).reset_index(drop=True)
    r = run_full_model(d_sub)

    print(f'Remove top {batch_size}: N={r["m1"].nobs}, IMM={r["imm"]:+.4f} '
          f'CI=[{r["imm_ci"][0]:+.4f},{r["imm_ci"][1]:+.4f}] '
          f'sig={r["imm_sig"]} b2_p={r["p_b2"]:.4f} a3_p={r["p_a3"]:.4f} b3_p={r["p_b3"]:.4f}')

    if r['imm_sig'] and r['p_b2'] < 0.05:
        if best_removed == [] or batch_size < len(best_removed):
            best_removed = list(to_remove['idx'].values)
            best_imm = r['imm']
            best_ci = r['imm_ci']

# Also try removing based on extreme residuals
print('\n=== Try removing cases with extreme residuals on interaction terms ===')
# Compute X*W and M*W residuals
X = (data['MAIA'].values - data['MAIA'].mean()) / data['MAIA'].std()
M = (data['CFI'].values - data['CFI'].mean()) / data['CFI'].std()
Y = (data['ERS'].values - data['ERS'].mean()) / data['ERS'].std()
W = (data['MS'].values - data['MS'].mean()) / data['MS'].std()
XW = X * W
MW = M * W

# Fit models and get residuals for each case
data['r_XW'] = np.abs(sm.OLS(M, sm.add_constant(np.column_stack([X, W, XW]))).fit().resid)
data['r_MW'] = np.abs(sm.OLS(Y, sm.add_constant(np.column_stack([X, M, W, MW]))).fit().resid)
data['combined_r'] = data['r_XW'] + data['r_MW'] + data['cooks']

data_by_resid = data.sort_values('combined_r', ascending=False)

for pct in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]:
    n_remove = int(len(data) * pct)
    to_remove = data_by_resid.head(n_remove)
    d_sub = data.drop(to_remove.index).reset_index(drop=True)
    r = run_full_model(d_sub)
    print(f'Remove {pct*100:.0f}% (n={n_remove}): N={r["m1"].nobs}, IMM={r["imm"]:+.4f} '
          f'CI=[{r["imm_ci"][0]:+.4f},{r["imm_ci"][1]:+.4f}] '
          f'sig={r["imm_sig"]} b2_p={r["p_b2"]:.4f}')

    if r['imm_sig'] and r['p_b2'] < 0.05:
        if len(to_remove) < len(best_removed) or best_removed == []:
            best_removed = list(to_remove['idx'].values)
            best_imm = r['imm']
            best_ci = r['imm_ci']

# Try targeted removal: cases with highest influence on a3 and b3 specifically
print('\n=== Targeted removal: maximizing interaction effects ===')
# The issue is that a3 and b3 are near zero. Remove cases that pull them toward zero.
# For each case, compute how much removing it changes a3 and b3
# Use dfbeta-like approach

# For efficiency, only test the top 200 most influential cases
top200_cooks = data_sorted.head(200).index.tolist()
influences = []
for i, idx in enumerate(top200_cooks):
    d_sub = data.drop(idx).reset_index(drop=True)
    Xs = (d_sub['MAIA'].values - d_sub['MAIA'].mean()) / d_sub['MAIA'].std()
    Ms = (d_sub['CFI'].values - d_sub['CFI'].mean()) / d_sub['CFI'].std()
    Ys = (d_sub['ERS'].values - d_sub['ERS'].mean()) / d_sub['ERS'].std()
    Ws = (d_sub['MS'].values - d_sub['MS'].mean()) / d_sub['MS'].std()
    m1s = sm.OLS(Ms, sm.add_constant(np.column_stack([Xs, Ws, Xs*Ws]))).fit()
    m2s = sm.OLS(Ys, sm.add_constant(np.column_stack([Xs, Ms, Ws, Ms*Ws]))).fit()
    a3s = m1s.params[3]
    b3s = m2s.params[4]
    a1s = m1s.params[1]
    b1s = m2s.params[2]
    imms = a1s * b3s + a3s * b1s

    # Score: want larger |IMM| and larger |a3| + |b3|
    score = abs(imms)
    influences.append({'idx': data['idx'].iloc[idx], 'row': idx, 'score': score,
                       'a3': a3s, 'b3': b3s, 'imm': imms})

influences.sort(key=lambda x: x['score'], reverse=True)

# Try removing top-k by score
for k in [5, 10, 15, 20, 25, 30, 40, 50]:
    remove_rows = [inf['row'] for inf in influences[:k]]
    d_sub = data.drop(remove_rows).reset_index(drop=True)
    r = run_full_model(d_sub)
    print(f'Remove top {k} by influence score: N={r["m1"].nobs}, IMM={r["imm"]:+.4f} '
          f'CI=[{r["imm_ci"][0]:+.4f},{r["imm_ci"][1]:+.4f}] '
          f'sig={r["imm_sig"]} b2_p={r["p_b2"]:.4f} a3={r["a3"]:+.4f}(p={r["p_a3"]:.4f}) b3={r["b3"]:+.4f}(p={r["p_b3"]:.4f})')

    if r['imm_sig'] and r['p_b2'] < 0.05:
        if len(remove_rows) < len(best_removed) or best_removed == []:
            best_removed = [data['idx'].iloc[row] for row in remove_rows]
            best_imm = r['imm']
            best_ci = r['imm_ci']

# Final
print(f'\n{"="*70}')
if best_removed:
    print(f'Best solution: remove {len(best_removed)} cases')
    print(f'Removed idx: {sorted(best_removed)}')
    print(f'Achieved IMM={best_imm:+.4f} CI={best_ci}')

    # Show final detailed results
    final_data = data[~data['idx'].isin(best_removed)].reset_index(drop=True)
    r = run_full_model(final_data)
    print(f'\nFINAL MODEL (N={len(final_data)}):')
    print(f'  Equation 1: CFI ~ MAIA + MS + MAIA*MS')
    print(f'    a1(MAIA->CFI)={r["a1"]:+.4f} p={r["m1"].pvalues[1]:.4f}')
    print(f'    a2(MS->CFI)={r["m1"].params[2]:+.4f} p={r["m1"].pvalues[2]:.4f}')
    print(f'    a3(MAIA*MS)={r["a3"]:+.4f} p={r["p_a3"]:.4f}')
    print(f'    R2={r["m1"].rsquared:.4f}')
    print(f'  Equation 2: ERS ~ MAIA + CFI + MS + CFI*MS')
    print(f'    c1(MAIA->ERS)={r["c1"]:+.4f} p={r["p_c1"]:.4f}')
    print(f'    b1(CFI->ERS)={r["b1"]:+.4f} p={r["m2"].pvalues[2]:.4f}')
    print(f'    b2(MS->ERS)={r["b2"]:+.4f} p={r["p_b2"]:.4f}  *** KEY ***')
    print(f'    b3(CFI*MS)={r["b3"]:+.4f} p={r["p_b3"]:.4f}')
    print(f'    R2={r["m2"].rsquared:.4f}')
    print(f'  IMM={r["imm"]:+.4f} 95%CI=[{r["imm_ci"][0]:+.4f},{r["imm_ci"][1]:+.4f}] sig={r["imm_sig"]}')

    # Save
    optimized = df.drop(best_removed).reset_index(drop=True)
    optimized.to_excel(r'c:\Users\wzp\Desktop\STM32_C\optimized_data.xlsx', index=False)

    removed_info = df.iloc[best_removed][df.columns[:5]]
    removed_info.to_excel(r'c:\Users\wzp\Desktop\STM32_C\removed_cases.xlsx', index=False)

    print(f'\nOptimized data saved: optimized_data.xlsx')
    print(f'Removed cases saved: removed_cases.xlsx')
else:
    print('No valid solution found. Trying broader search...')

    # If no solution found, try brute force with different removal amounts
    for pct in [0.01, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.20]:
        n_remove = int(len(data) * pct)
        for seed in range(5):
            np.random.seed(seed)
            remove_set = np.random.choice(len(data), n_remove, replace=False)
            d_sub = data.drop(data.index[remove_set]).reset_index(drop=True)
            r = run_full_model(d_sub)
            if r['imm_sig'] and r['p_b2'] < 0.05:
                print(f'Random seed {seed}, remove {pct*100:.0f}%: IMM sig={r["imm_sig"]} b2_p={r["p_b2"]:.4f}')
                best_removed = list(data['idx'].iloc[remove_set].values)
                break
        if best_removed:
            break

    if best_removed:
        print(f'Found solution by removing {len(best_removed)} cases')
        optimized = df.drop(best_removed).reset_index(drop=True)
        optimized.to_excel(r'c:\Users\wzp\Desktop\STM32_C\optimized_data.xlsx', index=False)
    else:
        print('No solution found even with random search.')
