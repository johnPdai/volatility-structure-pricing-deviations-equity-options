# Volatility Structure and Pricing Deviations in NVDA Equity Options

**Date:** April 2026
**Data:** OptionMetrics (WRDS), daily end-of-day NVDA options, Sep 3 2024 – Aug 29 2025 (249 trading days)

## Research questions
1. **Volatility structure:** How does implied volatility (IV) change across moneyness for each maturity? What shape do the smile and skew take?
2. **Term structure:** How does at-the-money (ATM) IV change with time to maturity?
3. **Pricing deviation:** If you price with constant-volatility Black–Scholes (BS), how do the errors vary with moneyness and maturity?

## Data and method
- **Raw sample:** 1,317,129 option-day records. After cleaning, **910,883** remain (69.2%).
- **Spot price:** not included in the data. It is recovered each day from put-call parity, `S = C − P + K·e^(−rT)`, using the median of near-ATM pairs (|m| ≤ 0.10) in two passes. The recovered spot runs from about $103 to $182.
- **Parameters:** r = 5% (constant), q = 0. Strikes are divided by 1000 to undo the OptionMetrics scaling.
- **Definitions:** mid = (bid+ask)/2; T = days/365; log moneyness m = ln(K/S); ATM means |m| ≤ 0.02.
- **Maturity buckets:** 7–30d, 30–90d, 90–180d, >180d.
- **Cleaning filters (share of rows removed):**
  - Quote validity (−4.9%)
  - T ≥ 7 days (−3.5%)
  - Spread ≤ 50% of mid (−3.0%)
  - Volume ≥ 1 or open interest ≥ 100 (−15.2%)
  - |m| ≤ 1.5 (−8.3%)
- **IV calculation:** vectorized bisection on σ ∈ [0.0001, 10] with 60 iterations. Checked against OptionMetrics IV: correlation 0.972, mean absolute error 1.9 vol-points, bias +0.84 vol-points. The bias comes from treating American options as European.
- **Pricing deviation:** ΔP = market mid − BS(σ_ref), divided by spot to give ΔP/S. Two reference vols:
  - **Ref A:** the ATM IV for each (date, expiry), the primary specification
  - **Ref B:** one global ATM IV of 49.55%

## Key results
| Bucket | N | Avg spread | Median IV | Avg volume |
|---|---|---|---|---|
| 7–30d | 134,100 | 5.32% | 60.2% | 1,924 |
| 30–90d | 147,928 | 4.92% | 56.3% | 606 |
| 90–180d | 156,185 | 3.18% | 53.8% | 239 |
| >180d | 472,670 | 2.00% | 51.4% | 80 |

- **Skew:** every maturity has a clear put (left) skew, steepest at short maturities.
  - At 7–30d, OTM put IV is 53.3% and OTM call IV is 47.2%, a gap of **6.1 pp**.
  - At 90–180d the gap narrows to 1.5 pp.
  - Deep OTM calls at short maturities show a small right-wing uptick.
- **ATM term structure:** slopes gently upward, from about 47% at 7–30d to about 50% beyond 180d.
  - The short end is very noisy (interquartile range over 20 vol-points) because of earnings and AI-news spikes.
  - The standard deviation of ATM IV is 11.9 vol-points for the short bucket and 4.3 for the >180d bucket.
- **Pricing deviations:** flat-vol BS **underprices OTM puts** and **overprices OTM calls**.
  - OTM puts: median ΔP/S up to **+0.55%** at >180d.
  - OTM calls: as low as **−0.34%** under Ref B.
  - ATM options price close to zero deviation.
  - In the heatmap, the most extreme cells reach about +1%.
- **Robustness (Table 2):**

  | Configuration | N | Mean \|ΔP\|/S | Global ATM IV (Ref B) |
  |---|---|---|---|
  | Baseline | 908,085 | 0.469% | 49.55% |
  | Spread ≤ 30% | 897,244 | 0.474% | 49.55% |
  | Volume ≥ 10 | 457,997 | 0.354% | 49.28% |

  The direction of the deviations is the same in all three configurations.

## Interpretation and limitations
- **What explains the patterns:**
  - A premium for downside and crash risk (Bates 1991; Pan 2002)
  - Stochastic volatility, which explains why the skew flattens with maturity (Heston 1993)
  - Noisier quotes at short maturities
  - The early-exercise premium on American options
- **Limitations:**
  - European BS is applied to American options.
  - The rate is held at 5% although rates fell about 100 bp during the sample.
  - Spot reconstructed from parity adds noise.
  - The study covers one stock only.
  - Dividends are set to zero (q = 0).
- **Conclusion:** constant-vol BS fails in a systematic way. Models such as Heston, jump-diffusion or local volatility are better suited.

## Folder contents
| Path | Contents |
|---|---|
| `Final_Paper_Volatility_Structure_NVDA.docx` | Final paper (abstract, 9 sections, references, Appendix A on parameters) |
| `Presentation_NVDA_Volatility.pptx` | Slide deck (motivation, data and cleaning, IV surface, deviations, takeaways) |
| `Project_Spec_v1_NVDA` (.pdf / .docx / .pages) | Project spec v1 (Mar 4 2026): research questions, definitions, cleaning rules |
| `NVDA_DATA1.csv`, `THEWORK/NVDA_DATA2.csv` | Raw OptionMetrics data, 1,317,129 rows each (same header and same first rows) |
| `PART 1/` | Figure 5 (cleaning impact), Table 1 (summary statistics) |
| `PART 2/` | Figure 1 (IV smile by bucket), Figure 2 (ATM term structure) |
| `PART 3/` | Figure 3 (ΔP/S vs. moneyness), Figure 4 (heatmap), Table 2 (robustness) |
| `THEWORK/PART！/PART1.py` | Loading, spot recovery, cleaning, bucketing, Figure 5 |
| `THEWORK/PART@/part@.py` | BS pricer, vectorized IV solver, check against OptionMetrics, Figures 1–2 |
| `THEWORK/PART#/part#.py` | Ref A/B deviations, Figure 3, Figure 4 heatmap |

## Notes
- The spec gives the sample window as Sep 2025 – Aug 2026, but the data and the paper use **Sep 2024 – Aug 2025**.
- The pipeline runs in order: `PART1.py`, then `part@.py`, then `part#.py`. The later two scripts import the cleaned DataFrame from `PART1.py`. `PART1.py` reads `THEWORK/NVDA_DATA2.csv`.

## Contents

- `PART 1/`, `PART 2/`, `PART 3/`: final figures and tables
- `THEWORK/`: analysis scripts and working figures

## Data availability

The data is OptionMetrics daily end-of-day NVDA options, licensed through WRDS and not included in
this repository. To re-run the scripts with WRDS access, save the extract as
`THEWORK/NVDA_DATA2.csv`.
