import numpy as np
from scipy.stats import norm 
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import importlib.util


def load_df_from_part1():
    """Load cleaned df from sibling PART1.py without requiring package-style imports."""
    part1_path = Path(__file__).resolve().parents[1] / 'PART！' / 'PART1.py'
    spec = importlib.util.spec_from_file_location('part1_module', part1_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load PART1 module from: {part1_path}')
    part1_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(part1_module)
    return part1_module.get_df()


df = load_df_from_part1()


def bs_price(S, K, r, q, T, sigma, flag):
    """
    Compute the Black-Scholes theoretical price of a European option.
    
    Parameters:
        S     : Spot price
        K     : Strike price
        r     : Risk-free rate (annualized, e.g. 0.05 = 5%)
        q     : Dividend yield (annualized, e.g. 0 = no dividend)
        T     : Time to maturity (annualized, e.g. 0.25 = 3 months)
        sigma : Volatility (annualized, e.g. 0.50 = 50%)
        flag  : 'C' = Call, 'P' = Put
    
    Returns: theoretical option price in dollars
    """

    # Input validation: ensure parameters are reasonable
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return np.nan
    
    # Compute d1 and d2, the intermediate variables in the BS formula
    # d1 = [ln(S/K) + (r - q + σ²/2)·T] / (σ·√T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if flag == 'C':
        # Call price = S·e^(-qT)·N(d1) - K·e^(-rT)·N(d2)
        price = (S * np.exp(-q * T) * norm.cdf(d1)
                 - K * np.exp(-r * T) * norm.cdf(d2))
    else:
        # Put price = K·e^(-rT)·N(-d2) - S·e^(-qT)·N(-d1)
        price = (K * np.exp(-r * T) * norm.cdf(-d2)
                 - S * np.exp(-q * T) * norm.cdf(-d1))
    
    return price


# Idea:
# 1. The BS price increases monotonically with sigma (higher sigma means a more expensive option)
# 2. Set lo = very small sigma and hi = very large sigma
# 3. Compute the midpoint mid = (lo + hi) / 2
# 4. If BS(mid) > market price, sigma is too large, so set hi = mid
# 5. If BS(mid) < market price, sigma is too small, so set lo = mid
# 6. Repeat until lo and hi are close enough

def bs_iv(C_mkt, S, K, r, q, T, flag, lo=0.0001, hi=10.0, tol=1e-6, max_iter=200):
    """
    Solve for the Black-Scholes implied volatility using bisection.
    
    Parameters:
        C_mkt : Observed market option price (mid price)
        Other parameters are the same as bs_price
    
    Returns: implied volatility (e.g. 0.45 = 45%), or NaN when no solution exists
    """

    # Basic checks
    if T <= 0 or C_mkt <= 0:
        return np.nan
    
    f_lo = bs_price(S, K, r, q, T, lo, flag) - C_mkt
    f_hi = bs_price(S, K, r, q, T, hi, flag) - C_mkt
    
    # Bisection requires opposite signs at the interval endpoints to bracket a root
    if f_lo * f_hi > 0:
        return np.nan   # 没有解
    
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        f_mid = bs_price(S, K, r, q, T, mid, flag) - C_mkt
        
        if abs(f_mid) < tol or (hi - lo) / 2 < tol:
            return mid  # 收敛
        
        if f_lo * f_mid < 0:
            hi = mid    # Root lies in the left half
        else:
            lo = mid    # Root lies in the right half
            f_lo = f_mid
    
    return (lo + hi) / 2.0  # 返回最终近似值

from scipy.special import ndtr  # Faster vectorized normal CDF than norm.cdf

def bs_price_vec(S, K, r, q, T, sigma, is_call):
    """
    向量化版 BS 定价（S, K, T, sigma 都是 numpy 数组）
    is_call: 布尔数组，True = Call, False = Put
    """
    sigma = np.maximum(sigma, 1e-8)          # Prevent division by zero
    sqrtT = np.sqrt(np.maximum(T, 1e-10))
    d1 = (np.log(np.maximum(S/K, 1e-10)) + (r - q + 0.5*sigma**2)*T) / (sigma*sqrtT)
    d2 = d1 - sigma * sqrtT
    
    call = S*np.exp(-q*T)*ndtr(d1) - K*np.exp(-r*T)*ndtr(d2)
    put  = K*np.exp(-r*T)*ndtr(-d2) - S*np.exp(-q*T)*ndtr(-d1)
    
    return np.where(is_call, call, put)


def bs_iv_vec(C_mkt, S, K, r, q, T, is_call, n_iter=60):
    """
    Vectorized bisection: solve all rows in the array at the same time.
    n_iter=60 is enough to reach 1e-9 precision.
    """
    lo = np.full(len(C_mkt), 1e-4)
    hi = np.full(len(C_mkt), 10.0)
    valid = (T > 0) & (C_mkt > 0) & (S > 0) & (K > 0)

    for _ in range(n_iter):
        mid_sig = (lo + hi) / 2.0
        f_lo  = bs_price_vec(S, K, r, q, T, lo,      is_call) - C_mkt
        f_mid = bs_price_vec(S, K, r, q, T, mid_sig, is_call) - C_mkt
        
        # If f_lo and f_mid have the same sign, the root is in the right half, so move lo to mid
        # Otherwise, the root is in the left half, so move hi to mid
        lo = np.where(valid & (f_lo * f_mid > 0), mid_sig, lo)
        hi = np.where(valid & (f_lo * f_mid <= 0), mid_sig, hi)

    result = (lo + hi) / 2.0
    
    # Mark rows with no valid bracket
    f_lo_check = bs_price_vec(S, K, r, q, T, np.full(len(C_mkt), 1e-4), is_call) - C_mkt
    f_hi_check = bs_price_vec(S, K, r, q, T, np.full(len(C_mkt), 10.0), is_call) - C_mkt
    no_bracket = ~valid | (f_lo_check * f_hi_check >= 0)
    result[no_bracket] = np.nan
    
    return result

r, q = 0.05, 0.0

# Extract DataFrame columns as NumPy arrays for faster computation
S       = df['spot'].values
K       = df['K'].values
T       = df['T'].values
C_mkt   = df['mid'].values
is_call = (df['cp_flag'].values == 'C')   # True/False 数组

# Compute IV for all rows at once (about 5 seconds)
import time
t0 = time.time()
df['our_iv'] = bs_iv_vec(C_mkt, S, K, r, q, T, is_call)
print(f"Elapsed time: {time.time()-t0:.1f}s")
print(f"Successfully computed: {df['our_iv'].notna().sum():,} rows")
print(f"No solution (NaN): {df['our_iv'].isna().sum():,} rows")


# Compare rows where both values are available
comp = df[df['our_iv'].notna() & df['impl_volatility'].notna()].copy()

corr = comp['our_iv'].corr(comp['impl_volatility'])
mae  = (comp['our_iv'] - comp['impl_volatility']).abs().mean()
bias = (comp['our_iv'] - comp['impl_volatility']).mean()

print(f"Correlation: {corr:.4f}")   # Expected > 0.97
print(f"Mean absolute error (MAE): {mae:.4f}")   # Expected about 0.019 (1.9 vol points)
print(f"Mean bias (Bias): {bias:.4f}")     # Expected about +0.008 (higher because no American-option adjustment)

# Scatter plot comparison
plt.figure(figsize=(6, 6))
plt.scatter(comp['impl_volatility'], comp['our_iv'], s=0.5, alpha=0.1)
plt.plot([0, 3], [0, 3], 'r--', lw=1, label='y = x')
plt.xlabel("OptionMetrics IV")
plt.ylabel("Our BS IV")
plt.title("Validation: Our IV vs OptionMetrics")
plt.legend()
plt.tight_layout()
plt.show()


BUCKET_ORDER  = ['7-30d', '30-90d', '90-180d', '>180d']
BUCKET_COLORS = ['#e6194b', '#f58231', '#3cb44b', '#4363d8']

# Keep only rows with valid IV values
df_iv = df[df['our_iv'].notna() & (df['our_iv'] > 0.01) & (df['our_iv'] < 5.0)].copy()

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for ax, bucket, color in zip(axes, BUCKET_ORDER, BUCKET_COLORS):
    sub = df_iv[df_iv['bucket'] == bucket].copy()
    
    # Snapshot scatter for one representative day
    dates  = sorted(sub['date'].unique())
    snap   = sub[sub['date'] == dates[len(dates)//2]]   # 取中间那天
    ax.scatter(snap['log_moneyness'], snap['our_iv'],
               s=8, alpha=0.4, color=color,
               label=f"Snapshot ({dates[len(dates)//2].date()})")
    
    # Line plot: bin by moneyness and take the median in each bin
    # This shows the average smile shape
    bins = np.linspace(-0.75, 0.75, 50)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    sub['m_bin'] = pd.cut(sub['log_moneyness'], bins=bins, labels=bin_centers)
    median_iv = sub.groupby('m_bin', observed=True)['our_iv'].median()
    
    x = median_iv.index.astype(float)
    y = median_iv.values
    ok = ~np.isnan(y)
    
    ax.plot(x[ok], y[ok], lw=2.5, color=color, label='Sample median')
    
    # Styling
    ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5, label='ATM (m=0)')
    ax.set_title(f'Bucket: {bucket}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Log Moneyness  ln(K/S)')
    ax.set_ylabel('Implied Volatility')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.set_xlim(-0.7, 0.7)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Figure 1: IV Smile by Maturity Bucket', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('Figure1_IV_smile.png', dpi=150)
plt.show()

# ATM definition: |log_moneyness| ≤ 0.02 (roughly within ±2%)
atm = df_iv[df_iv['log_moneyness'].abs() <= 0.02].copy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Panel A: IV versus days to maturity (all dates combined)
atm['T_days'] = atm['T'] * 365

ax1.scatter(atm['T_days'], atm['our_iv'],
            s=2, alpha=0.1, color='steelblue', label='All observations')

# Bin by days and take the median to see the overall trend
ts_med = atm.groupby(atm['T_days'].round(0))['our_iv'].median()
ax1.plot(ts_med.index, ts_med.values, color='navy', lw=2.5, label='Median')

ax1.set_xlabel('Days to Maturity')
ax1.set_ylabel('ATM Implied Volatility')
ax1.set_title('(A) ATM IV vs Maturity (All Dates)')
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f'{y:.0%}'))
ax1.legend()
ax1.grid(True, alpha=0.3)

# Panel B: ATM IV time series by bucket
BUCKET_COLORS = {'7-30d':'#e6194b','30-90d':'#f58231','90-180d':'#3cb44b','>180d':'#4363d8'}

for bucket, color in BUCKET_COLORS.items():
    sub = atm[atm['bucket'] == bucket]
    ts  = sub.groupby('date')['our_iv'].median()
    ax2.plot(ts.index, ts.values, lw=1.5, color=color, label=bucket, alpha=0.85)

ax2.set_xlabel('Date')
ax2.set_ylabel('Median ATM IV')
ax2.set_title('(B) ATM IV Time Series by Bucket')
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f'{y:.0%}'))
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.tick_params(axis='x', rotation=30)

plt.suptitle('Figure 2: Term Structure of ATM Implied Volatility', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('Figure2_term_structure.png', dpi=150)
plt.show()