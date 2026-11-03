import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / 'NVDA_DATA2.csv'  # path to the dataset

#1. Load the dataset
df = pd.read_csv(DATA_PATH, parse_dates=['date', 'exdate'])  


# 2. Data preprocessing
# transform the data back to the original scale
df['K'] = df['strike_price'] / 1000.0

df['mid'] = (df['best_bid'] + df['best_offer']) / 2.0

df['T'] = (df['exdate'] - df['date']).dt.days / 365.0

# spread percentage is the difference between the best offer and best bid, divided by the mid price
df['spread_pct'] = (df['best_offer'] - df['best_bid']) / df['mid']

# 3. reverse calculation to find underlying price
r = 0.05   # Fed funds rate
q = 0.0    # NVDA 0% dividend yield

calls = df[df['cp_flag'] == 'C'][['date','exdate','K','mid','T']].rename(columns={'mid':'C_mid'})
puts  = df[df['cp_flag'] == 'P'][['date','exdate','K','mid','T']].rename(columns={'mid':'P_mid'})

# merge calls and puts on date, exdate, K, T to find pairs of call and put with the same strike and maturity
pairs = calls.merge(puts, on=['date','exdate','K','T'], how='inner')

# get rid of non-possible pairs where either call or put price is zero, or time to maturity is too short (less than 7 days)
pairs = pairs[(pairs['C_mid'] > 0) & (pairs['P_mid'] > 0) & (pairs['T'] >= 7/365)]

# calculate the parity price for each pair
pairs['S_parity'] = pairs['C_mid'] - pairs['P_mid'] + pairs['K'] * np.exp(-r * pairs['T'])

# 1st round: take the median of parity prices for each date as a rough estimate of the underlying price
spot_rough = pairs.groupby('date')['S_parity'].median().reset_index()
spot_rough.columns = ['date', 'S_rough']

# 2nd round: only keep near-ATM pairs (|ln(K/S_rough)| ≤ 0.10) for refined estimation
pairs = pairs.merge(spot_rough, on='date')
pairs['m_approx'] = np.log(pairs['K'] / pairs['S_rough'])
pairs_atm = pairs[pairs['m_approx'].abs() <= 0.10]

spot = pairs_atm.groupby('date')['S_parity'].median().reset_index()
spot.columns = ['date', 'spot']

df = df.merge(spot, on='date', how='inner')

# Log Moneyness：m = ln(K/S)
# m > 0 → OTM Call
# m < 0 → OTM Put
# m ≈ 0 → ATM
df['log_moneyness'] = np.log(df['K'] / df['spot'])

print(f"起始行数: {len(df):,}")

# filter1: valid quotes: best_bid > 0, best_offer ≥ best_bid, mid > 0
df = df[(df['best_bid'] > 0) & (df['best_offer'] >= df['best_bid']) & (df['mid'] > 0)]

# filter2: time to maturity ≥ 7 days (options close to expiration are affected by microstructure noise)
df = df[df['T'] >= 7/365]

# filter3: spread percentage ≤ 50% (exclude illiquid options with wide bid-ask spreads)
df = df[df['spread_pct'] <= 0.50]

# filter4: liquidity —— volume ≥ 1 or open interest ≥ 100
df = df[(df['volume'] >= 1) | (df['open_interest'] >= 100)]

# filter5: extreme strike prices (|m| ≤ 1.5, keep options within a reasonable range)
df = df[(df['log_moneyness'] >= -1.5) & (df['log_moneyness'] <= 1.5)]


# assign each option to a bucket based on its time to maturity
def assign_bucket(T):
    days = T * 365
    if   days <= 30:  return '7-30d'
    elif days <= 90:  return '30-90d'
    elif days <= 180: return '90-180d'
    else:             return '>180d'

df['bucket'] = df['T'].apply(assign_bucket)

def get_df():
    return df.copy()

if __name__ == '__main__':

# ── Reload the data so raw remains the original dataset ─────────────
    raw = pd.read_csv(DATA_PATH, parse_dates=['date', 'exdate'])

# Compute derived fields for the raw copy
    raw['K']             = raw['strike_price'] / 1000.0
    raw['mid']           = (raw['best_bid'] + raw['best_offer']) / 2.0
    raw['T']             = (raw['exdate'] - raw['date']).dt.days / 365.0
    raw['spread_pct']    = (raw['best_offer'] - raw['best_bid']) / raw['mid']
    raw = raw.merge(spot, on='date', how='inner')
    raw['log_moneyness'] = np.log(raw['K'] / raw['spot'])

# ── Clean a copy of the raw data to produce clean ────────────────────
    clean = raw.copy()
    clean = clean[(clean['best_bid'] > 0) & (clean['best_offer'] >= clean['best_bid']) & (clean['mid'] > 0)]
    clean = clean[clean['T'] >= 7/365]
    clean = clean[clean['spread_pct'] <= 0.50]
    clean = clean[(clean['volume'] >= 1) | (clean['open_interest'] >= 100)]
    clean = clean[(clean['log_moneyness'] >= -1.5) & (clean['log_moneyness'] <= 1.5)]
    clean['bucket'] = clean['T'].apply(assign_bucket)

    print(f"Raw rows:   {len(raw):,}")
    print(f"Clean rows: {len(clean):,}")

# ── Draw a three-panel comparison figure ────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle('Figure 5: Data Cleaning Impact – NVDA Options\n(Sep 2024 – Aug 2025)',
                 fontsize=13, fontweight='bold', y=1.01)

# ── Panel A: spread distribution (before vs after overlay) ──────────
    spread_raw = (raw['best_offer'] - raw['best_bid']) / raw['mid']
    spread_raw = spread_raw.replace([np.inf, -np.inf], np.nan).dropna()
    spread_cln = (clean['best_offer'] - clean['best_bid']) / clean['mid']

# Overlay both histograms on the same axes using transparency for comparison
    axes[0].hist(np.clip(spread_raw, 0, 2), bins=80, alpha=0.5, color='#d62728',
                 label=f'Before (n={len(raw):,})', density=True)
    axes[0].hist(np.clip(spread_cln, 0, 2), bins=80, alpha=0.6, color='#2ca02c',
                 label=f'After (n={len(clean):,})', density=True)

    axes[0].set_xlabel('Bid-Ask Spread / Mid', fontsize=11)
    axes[0].set_ylabel('Density', fontsize=11)
    axes[0].set_title('(A) Spread Distribution', fontsize=11)
    axes[0].legend(fontsize=9)
    axes[0].set_xlim(0, 2)

# ── Panel B: moneyness distribution (before vs after overlay) ───────
    lm_raw = raw['log_moneyness'].dropna()
    lm_cln = clean['log_moneyness'].dropna()

    axes[1].hist(np.clip(lm_raw, -2, 2), bins=80, alpha=0.5, color='#d62728',
                 density=True, label='Before')
    axes[1].hist(np.clip(lm_cln, -2, 2), bins=80, alpha=0.6, color='#2ca02c',
                 density=True, label='After')
    axes[1].axvline(0, color='k', linestyle='--', lw=1, label='ATM')

    axes[1].set_xlabel('Log Moneyness  ln(K/S)', fontsize=11)
    axes[1].set_title('(B) Moneyness Distribution', fontsize=11)
    axes[1].legend(fontsize=9)

# ── Panel C: daily contract count (before vs after lines) ───────────
    raw_daily = raw.groupby('date').size().reset_index(name='count_raw')
    cln_daily = clean.groupby('date').size().reset_index(name='count_clean')
    merged = raw_daily.merge(cln_daily, on='date', how='inner')

    axes[2].plot(merged['date'], merged['count_raw'],   color='#d62728',
                 lw=1.2, alpha=0.8, label='Before')
    axes[2].plot(merged['date'], merged['count_clean'], color='#2ca02c',
                 lw=1.5, label='After')

    axes[2].set_xlabel('Date', fontsize=11)
    axes[2].set_ylabel('Contracts per Day', fontsize=11)
    axes[2].set_title('(C) Daily Contract Count', fontsize=11)
    axes[2].legend(fontsize=9)
    axes[2].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    plt.savefig('Figure5_cleaning_impact.png', dpi=150, bbox_inches='tight')
    plt.show()

    summary = clean.groupby('bucket').size()
    print(summary)

