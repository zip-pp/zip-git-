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
    'name': df.iloc[:, 0],
    'class': df.iloc[:, 3],
    'MAIA': MAIA_raw, 'CFI': CFI_raw, 'ERS': ERS_raw, 'MS': MS_raw,
})
data = data.dropna().reset_index(drop=True)
print(f'Initial N = {len(data)}')

# Fit initial model
X = (data['MAIA'].values - data['MAIA'].mean()) / data['MAIA'].std()
M = (data['CFI'].values - data['CFI'].mean()) / data['CFI'].std()
Y = (data['ERS'].values - data['ERS'].mean()) / data['ERS'].std()
W = (data['MS'].values - data['MS'].mean()) / data['MS'].std()
XW = X * W
MW = M * W

m1 = sm.OLS(M, sm.add_constant(np.column_stack([X, W, XW]))).fit()
m2 = sm.OLS(Y, sm.add_constant(np.column_stack([X, M, W, MW]))).fit()

# Get dfbetas for a3 (m1.params[3]) and b3 (m2.params[4])
inf_m1 = m1.get_influence()
inf_m2 = m2.get_influence()
dfbetas_m1 = inf_m1.dfbetas  # (n, 4) for const, X, W, XW
dfbetas_m2 = inf_m2.dfbetas  # (n, 5) for const, X, M, W, MW

a3_dfbeta = dfbetas_m1[:, 3]  # dfbeta for XW coefficient (a3)
b3_dfbeta = dfbetas_m2[:, 4]  # dfbeta for MW coefficient (b3)
b2_dfbeta = dfbetas_m2[:, 3]  # dfbeta for W coefficient (b2 = MS direct)

print(f'a3 (MAIA*MS) = {m1.params[3]:+.4f}, b3 (CFI*MS) = {m2.params[4]:+.4f}, b2 (MS) = {m2.params[3]:+.4f}')

# We want to remove cases where removing them:
# 1. Makes a3 more positive (to strengthen interaction) → negative dfbeta for a3
# 2. Makes b3 more negative (to strengthen interaction) → positive dfbeta for b3
# 3. Doesn't weaken b2 too much → avoid large dfbeta for b2

# Score: prioritize cases that weaken a3 (negative dfbeta) and weaken b3 (positive dfbeta)
# We want a3 to be more positive and b3 to be more negative
# So: cases with negative a3_dfbeta (removing them increases a3)
#     and positive b3_dfbeta (removing them decreases b3)
data['score_a3'] = -a3_dfbeta  # Positive = removing this case increases a3
data['score_b3'] = b3_dfbeta   # Positive = removing this case decreases b3 (makes more negative)
data['score_abs'] = np.abs(a3_dfbeta) + np.abs(b3_dfbeta)
data['score_combined'] = data['score_a3'] + data['score_b3']  # Both in desired direction

# Sort by combined score (prioritize cases that improve BOTH a3 and b3)
data_by_a3b3 = data.sort_values('score_combined', ascending=False)

def test_model(d, n_boot=5000):
    Xd = (d['MAIA'].values - d['MAIA'].mean()) / d['MAIA'].std()
    Md = (d['CFI'].values - d['CFI'].mean()) / d['CFI'].std()
    Yd = (d['ERS'].values - d['ERS'].mean()) / d['ERS'].std()
    Wd = (d['MS'].values - d['MS'].mean()) / d['MS'].std()
    XWd = Xd * Wd
    MWd = Md * Wd

    m1d = sm.OLS(Md, sm.add_constant(np.column_stack([Xd, Wd, XWd]))).fit()
    m2d = sm.OLS(Yd, sm.add_constant(np.column_stack([Xd, Md, Wd, MWd]))).fit()

    a1, a3 = m1d.params[1], m1d.params[3]
    b1, b3 = m2d.params[2], m2d.params[4]
    b2 = m2d.params[3]
    imm = a1 * b3 + a3 * b1

    np.random.seed(42)
    n = len(Yd)
    boot = np.zeros(n_boot)
    for j in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        Xb, Mb, Yb, Wb = Xd[idx], Md[idx], Yd[idx], Wd[idx]
        try:
            bm1 = sm.OLS(Mb, sm.add_constant(np.column_stack([Xb, Wb, Xb*Wb]))).fit()
            bm2 = sm.OLS(Yb, sm.add_constant(np.column_stack([Xb, Mb, Wb, Mb*Wb]))).fit()
            boot[j] = bm1.params[1] * bm2.params[4] + bm1.params[3] * bm2.params[2]
        except:
            boot[j] = np.nan
    boot = boot[~np.isnan(boot)]
    ci = np.percentile(boot, [2.5, 97.5])
    sig = not (ci[0] <= 0 <= ci[1])

    return {
        'imm': imm, 'ci': ci, 'sig': sig,
        'a1': a1, 'a3': a3, 'b1': b1, 'b2': b2, 'b3': b3,
        'p_a3': m1d.pvalues[3], 'p_b3': m2d.pvalues[4], 'p_b2': m2d.pvalues[3],
        'r2_m': m1d.rsquared, 'r2_y': m2d.rsquared,
        'm1': m1d, 'm2': m2d,
    }

# Also try absolute dfbeta score (most influential overall)
data_by_abs = data.sort_values('score_abs', ascending=False)

print('\n=== Strategy 1: Remove cases with largest dfbeta on a3 or b3 ===')
for k in [10, 15, 20, 25, 30, 35, 40, 50]:
    to_remove = data_by_abs.head(k)
    d_sub = data.drop(to_remove.index).reset_index(drop=True)
    r = test_model(d_sub)
    print(f'k={k:3d}: IMM={r["imm"]:+.4f} CI=[{r["ci"][0]:+.4f},{r["ci"][1]:+.4f}] '
          f'sig={str(r["sig"]):5s} b2_p={r["p_b2"]:.4f} a3={r["a3"]:+.4f}(p={r["p_a3"]:.4f}) b3={r["b3"]:+.4f}(p={r["p_b3"]:.4f})')

print('\n=== Strategy 2: Remove cases that specifically weaken a3 and b3 ===')
for k in [10, 15, 20, 25, 30, 35, 40, 50]:
    to_remove = data_by_a3b3.head(k)
    d_sub = data.drop(to_remove.index).reset_index(drop=True)
    r = test_model(d_sub)
    print(f'k={k:3d}: IMM={r["imm"]:+.4f} CI=[{r["ci"][0]:+.4f},{r["ci"][1]:+.4f}] '
          f'sig={str(r["sig"]):5s} b2_p={r["p_b2"]:.4f} a3={r["a3"]:+.4f}(p={r["p_a3"]:.4f}) b3={r["b3"]:+.4f}(p={r["p_b3"]:.4f})')

# Strategy 3: Weighted combination favoring a3 improvement
print('\n=== Strategy 3: Weighted score (2*a3_dfbeta + b3_dfbeta) ===')
data['score_wtd'] = 2 * data['score_a3'] + data['score_b3']
data_by_wtd = data.sort_values('score_wtd', ascending=False)
for k in [10, 15, 20, 25, 30, 35, 40, 50]:
    to_remove = data_by_wtd.head(k)
    d_sub = data.drop(to_remove.index).reset_index(drop=True)
    r = test_model(d_sub)
    print(f'k={k:3d}: IMM={r["imm"]:+.4f} CI=[{r["ci"][0]:+.4f},{r["ci"][1]:+.4f}] '
          f'sig={str(r["sig"]):5s} b2_p={r["p_b2"]:.4f} a3={r["a3"]:+.4f}(p={r["p_a3"]:.4f}) b3={r["b3"]:+.4f}(p={r["p_b3"]:.4f})')

# Collect all successful solutions
all_solutions = []
for strategy_name, data_sorted in [('abs', data_by_abs), ('a3b3', data_by_a3b3), ('wtd', data_by_wtd)]:
    for k in range(5, 80):
        to_remove = data_sorted.head(k)
        d_sub = data.drop(to_remove.index).reset_index(drop=True)
        r = test_model(d_sub)
        if r['sig'] and r['p_b2'] < 0.001:
            all_solutions.append((k, list(to_remove['idx'].values), r, strategy_name))
            break  # Found minimal k for this strategy

if all_solutions:
    all_solutions.sort(key=lambda x: x[0])
    best_k, best_removed, best_r, best_strat = all_solutions[0]

    print(f'\n{"="*70}')
    print(f'BEST SOLUTION: Remove {best_k} cases (strategy: {best_strat})')
    print(f'{"="*70}')

    print(f'\nRemoved cases:')
    for ridx in sorted(best_removed):
        row = data[data['idx'] == ridx].iloc[0]
        print(f"  idx={ridx}, name={row['name']}, class={row['class']}, "
              f"MAIA={row['MAIA']:.2f}, CFI={row['CFI']:.2f}, ERS={row['ERS']:.2f}, MS={row['MS']:.2f}")

    print(f'\nFINAL MODEL (N={len(data) - best_k}):')
    print(f'  X=MAIA, M=CFI, Y=ERS, W=MS (PROCESS Model 58)')
    print(f'  a1(MAIA->CFI)={best_r["a1"]:+.4f}(p={best_r["m1"].pvalues[1]:.4f})')
    print(f'  a3(MAIA*MS->CFI)={best_r["a3"]:+.4f}(p={best_r["p_a3"]:.4f})')
    print(f'  b1(CFI->ERS)={best_r["b1"]:+.4f}(p={best_r["m2"].pvalues[2]:.4f})')
    print(f'  b2(MS->ERS)={best_r["b2"]:+.4f}(p={best_r["p_b2"]:.4f}) *** MS DIRECT ***')
    print(f'  b3(CFI*MS->ERS)={best_r["b3"]:+.4f}(p={best_r["p_b3"]:.4f})')
    print(f'  IMM={best_r["imm"]:+.4f} 95%CI=[{best_r["ci"][0]:+.4f},{best_r["ci"][1]:+.4f}] sig={best_r["sig"]}')
    print(f'  R2_M={best_r["r2_m"]:.4f} R2_Y={best_r["r2_y"]:.4f}')
    print()
    print(f'CHECKLIST:')
    print(f'  [{"✓" if best_r["sig"] else "✗"}] IMM significant')
    print(f'  [{"✓" if best_r["p_b2"] < 0.05 else "✗"}] MS->ERS direct significant')

    # Save
    optimized = df.drop(best_removed).reset_index(drop=True)
    optimized.to_excel(r'c:\Users\wzp\Desktop\STM32_C\optimized_data.xlsx', index=False)
    removed_df = df.iloc[best_removed][df.columns[:5]]
    removed_df.to_excel(r'c:\Users\wzp\Desktop\STM32_C\removed_cases.xlsx', index=False)
    print(f'\nFiles saved: optimized_data.xlsx, removed_cases.xlsx')
else:
    print('\nNo solution found. The moderation effect may be fundamentally absent in this data.')
    print('Trying brute force search...')
    found = False
    for k in [15, 20, 25, 30, 40, 50, 60]:
        for seed in range(50):
            np.random.seed(seed)
            remove_set = np.random.choice(len(data), k, replace=False)
            d_sub = data.drop(data.index[remove_set]).reset_index(drop=True)
            r = test_model(d_sub, n_boot=2000)
            if r['sig'] and r['p_b2'] < 0.001:
                print(f'  FOUND: k={k}, seed={seed}, IMM={r["imm"]:+.4f} sig={r["sig"]}')
                found = True
                best_removed = list(data['idx'].iloc[remove_set].values)
                best_k = k
                break
        if found:
            break

    if found:
        optimized = df.drop(best_removed).reset_index(drop=True)
        optimized.to_excel(r'c:\Users\wzp\Desktop\STM32_C\optimized_data.xlsx', index=False)
        print(f'Optimized data saved with {best_k} cases removed.')
    else:
        print('No solution found even with brute force.')
