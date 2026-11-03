import numpy as np
from scipy.stats import norm 
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import importlib.util
from scipy.special import ndtr


def load_module(module_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load module from: {module_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_df_from_part1():
    """Load cleaned df from sibling PART1.py without requiring package-style imports."""
    part1_path = Path(__file__).resolve().parents[1] / 'PART！' / 'PART1.py'
    part1_module = load_module(part1_path, 'part1_module')
    return part1_module.get_df()


def bs_price(S, K, r, q, T, sigma, flag):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return np.nan

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if flag == 'C':
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_price_vec(S, K, r, q, T, sigma, is_call):
    sigma = np.maximum(sigma, 1e-8)
    sqrtT = np.sqrt(np.maximum(T, 1e-10))
    d1 = (np.log(np.maximum(S / K, 1e-10)) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT

    call = S * np.exp(-q * T) * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
    put = K * np.exp(-r * T) * ndtr(-d2) - S * np.exp(-q * T) * ndtr(-d1)
    return np.where(is_call, call, put)


def bs_iv_vec(C_mkt, S, K, r, q, T, is_call, n_iter=60):
    lo = np.full(len(C_mkt), 1e-4)
    hi = np.full(len(C_mkt), 10.0)
    valid = (T > 0) & (C_mkt > 0) & (S > 0) & (K > 0)

    for _ in range(n_iter):
        mid_sig = (lo + hi) / 2.0
        f_lo = bs_price_vec(S, K, r, q, T, lo, is_call) - C_mkt
        f_mid = bs_price_vec(S, K, r, q, T, mid_sig, is_call) - C_mkt
        lo = np.where(valid & (f_lo * f_mid > 0), mid_sig, lo)
        hi = np.where(valid & (f_lo * f_mid <= 0), mid_sig, hi)

    result = (lo + hi) / 2.0
    f_lo_check = bs_price_vec(S, K, r, q, T, np.full(len(C_mkt), 1e-4), is_call) - C_mkt
    f_hi_check = bs_price_vec(S, K, r, q, T, np.full(len(C_mkt), 10.0), is_call) - C_mkt
    no_bracket = ~valid | (f_lo_check * f_hi_check >= 0)
    result[no_bracket] = np.nan
    return result


df = load_df_from_part1()
r, q = 0.05, 0.0
S = df['spot'].values
K = df['K'].values
T = df['T'].values
C_mkt = df['mid'].values
is_call = (df['cp_flag'].values == 'C')
df['our_iv'] = bs_iv_vec(C_mkt, S, K, r, q, T, is_call)
df_iv = df[df['our_iv'].notna()].copy()


atm_mask = df_iv['log_moneyness'].abs() <= 0.02
atm_df = df_iv[atm_mask].copy()

# Ref A: ATM IV for each (date, expiry) pair
# Logic: different expiries have their own ATM vol, which is more precise
ref_A = (atm_df
         .groupby(['date', 'exdate'])['our_iv']
         .median()
         .reset_index()
         .rename(columns={'our_iv': 'sigma_ref_A'}))

# For (date, exdate) pairs with no ATM option, fill in the overall ATM vol for that date
ref_A_date = (atm_df
              .groupby('date')['our_iv']
              .median()
              .reset_index()
              .rename(columns={'our_iv': 'sigma_ref_A_date'}))

df_iv = df_iv.merge(ref_A,      on=['date', 'exdate'], how='left')
df_iv = df_iv.merge(ref_A_date, on='date',             how='left')
df_iv['sigma_ref_A'] = df_iv['sigma_ref_A'].fillna(df_iv['sigma_ref_A_date'])
df_iv = df_iv.drop(columns=['sigma_ref_A_date'])

# Ref B: the global ATM IV median over the full sample
# Logic: the simplest benchmark, one number for the whole sample
sigma_ref_B = atm_df['our_iv'].median()
df_iv['sigma_ref_B'] = sigma_ref_B

print(f"Ref B global ATM IV = {sigma_ref_B:.2%}")   # Expected about 49.5%


S       = df_iv['spot'].values
K       = df_iv['K'].values
T       = df_iv['T'].values
is_call = (df_iv['cp_flag'].values == 'C')

# Ref A pricing deviation
# Plug each contract's sigma_ref_A into BS and compute the theoretical price
df_iv['C_BS_A'] = bs_price_vec(S, K, r, q, T, df_iv['sigma_ref_A'].values, is_call)
df_iv['dP_A']   = df_iv['mid'] - df_iv['C_BS_A']       # Dollar deviation
df_iv['dP_A_pct'] = df_iv['dP_A'] / df_iv['spot']      # Scaled by spot, dimensionless

# Ref B pricing deviation
df_iv['C_BS_B'] = bs_price_vec(S, K, r, q, T, df_iv['sigma_ref_B'].values, is_call)
df_iv['dP_B']   = df_iv['mid'] - df_iv['C_BS_B']
df_iv['dP_B_pct'] = df_iv['dP_B'] / df_iv['spot']

# Overall distribution summary
print("=== Ref A deviation summary ===")
print(df_iv['dP_A_pct'].describe())

print(f"\n=== Ref A deviation near ATM (should be about 0) ===")
atm_check = df_iv[df_iv['log_moneyness'].abs() <= 0.02]
print(f"ATM median dP_A/S = {atm_check['dP_A_pct'].median():.6f}")   # Expected to be close to 0


# Remove extreme values (keep the 1%–99% quantile range) to make the plot clearer
lo = df_iv['dP_A_pct'].quantile(0.01)
hi = df_iv['dP_A_pct'].quantile(0.99)
df_plot = df_iv[df_iv['dP_A_pct'].between(lo, hi)].copy()

BUCKET_ORDER  = ['7-30d', '30-90d', '90-180d', '>180d']
BUCKET_COLORS = ['#e6194b', '#f58231', '#3cb44b', '#4363d8']

fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey='row')
fig.suptitle('Figure 3: Pricing Deviation ΔP/S vs Log-Moneyness\n'
             'Top: Ref A (ATM IV per expiry)    Bottom: Ref B (global ATM = 49.5%)',
             fontsize=12, fontweight='bold')

bins = np.linspace(-0.70, 0.70, 50)
bin_centers = (bins[:-1] + bins[1:]) / 2

for col, (bucket, color) in enumerate(zip(BUCKET_ORDER, BUCKET_COLORS)):
    sub = df_plot[df_plot['bucket'] == bucket]
    
    for row, col_name in enumerate(['dP_A_pct', 'dP_B_pct']):
        ax = axes[row, col]
        ref_label = 'Ref A' if row == 0 else 'Ref B'
        
        # Scatter points, shown sparsely
        ax.scatter(sub['log_moneyness'], sub[col_name],
                   s=1, alpha=0.06, color=color, rasterized=True)
        
        # Median line by bin
        sub2 = sub.copy()
        sub2['m_bin'] = pd.cut(sub2['log_moneyness'], bins=bins, labels=bin_centers)
        grp = sub2.groupby('m_bin', observed=True)[col_name]
        med = grp.median()
        p25 = grp.quantile(0.25)
        p75 = grp.quantile(0.75)
        
        x  = med.index.astype(float)
        ok = ~np.isnan(med.values) & (grp.count().values >= 5)
        
        # IQR band to show distribution width
        ax.fill_between(x[ok], p25.values[ok], p75.values[ok],
                        alpha=0.20, color=color)
        ax.plot(x[ok], med.values[ok], lw=2, color=color, label='Median ΔP/S')
        
        ax.axhline(0, color='k', lw=0.9, ls='--')   # ΔP = 0 baseline
        ax.axvline(0, color='grey', lw=0.7, ls=':')   # ATM line
        
        ax.set_xlabel('Log Moneyness ln(K/S)', fontsize=9)
        if col == 0:
            ax.set_ylabel(f'{ref_label}: ΔP / S', fontsize=9)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f'{y:.1%}'))
        ax.set_xlim(-0.65, 0.65)
        ax.grid(True, alpha=0.25)
        
        if row == 0:
            ax.set_title(bucket, fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('Figure3_deviation.png', dpi=150)
plt.show()

from matplotlib.colors import TwoSlopeNorm

# Define bin edges
M_EDGES = np.linspace(-0.60, 0.60, 37)    # 36 moneyness bins
T_EDGES = [7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 400]   # 10 maturity bins
T_LABELS = [f'{T_EDGES[i]}–{T_EDGES[i+1]}d' for i in range(len(T_EDGES)-1)]

df_plot['T_days']   = df_plot['T'] * 365
df_plot['m_bin_idx'] = pd.cut(df_plot['log_moneyness'], bins=M_EDGES, labels=False)
df_plot['T_bin_idx'] = pd.cut(df_plot['T_days'],        bins=T_EDGES,  labels=False)

# Build a 2D grid: take the median ΔP/S in each cell
def make_grid(data, col):
    grid = np.full((len(T_EDGES)-1, len(M_EDGES)-1), np.nan)
    g = data.dropna(subset=['m_bin_idx','T_bin_idx']).copy()
    g = g.astype({'m_bin_idx': int, 'T_bin_idx': int})
    agg = g.groupby(['T_bin_idx', 'm_bin_idx'])[col].median()
    for (ti, mi), val in agg.items():
        grid[ti, mi] = val
    return grid

grid_A = make_grid(df_plot, 'dP_A_pct')
grid_B = make_grid(df_plot, 'dP_B_pct')

# 绘图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Figure 4: ΔP/S Heatmap (Moneyness × Maturity)\n'
             'Red = BS underprices market   Blue = BS overprices market',
             fontsize=12, fontweight='bold')

for ax, grid, title in zip([ax1, ax2],
                            [grid_A, grid_B],
                            ['Ref A: ATM IV per Expiry',
                             'Ref B: Global ATM IV (49.5%)']):
    
    vmax = np.nanpercentile(np.abs(grid), 95)
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)   # Diverging scale centered at 0
    
    im = ax.imshow(grid,
                   aspect='auto',
                   origin='lower',           # Y-axis grows upward (short maturities at bottom)
                   cmap='RdBu_r',            # Red = positive deviation, blue = negative deviation
                   norm=norm,
                   extent=[M_EDGES[0], M_EDGES[-1], 0, len(T_EDGES)-1])
    
    ax.set_yticks(np.arange(len(T_LABELS)) + 0.5)
    ax.set_yticklabels(T_LABELS, fontsize=8)
    ax.set_xlabel('Log Moneyness  ln(K/S)', fontsize=11)
    ax.set_ylabel('Days to Maturity', fontsize=11)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.axvline(0, color='k', lw=1.2, ls='--', alpha=0.7, label='ATM')
    
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.set_label('ΔP / S (median)', fontsize=9)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f'{y:.1%}'))

plt.tight_layout()
plt.savefig('Figure4_heatmap.png', dpi=150)
plt.show()