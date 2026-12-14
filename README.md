# CRR auction prices vs futures-implied CRR prices in ERCOT

Do ERCOT's monthly CRR auctions price congestion consistently differently from what nodal futures imply?

- A **nodal futures** contract settles on the average price of electricity at one location (a hub, load zone or
  single node) over a delivery month and block of hours.
- A **CRR obligation** from A to B pays the *difference* between the prices at B and at A over the same hours. Its
  auction price is what the market pays up front for that difference.
- Going long futures at B and short at A pays the same difference, so `F_B - F_A` is a futures-implied price for the
  CRR. The analysis measures the gap between the two:

  `G(A->B) = (F_B - F_A) - (pi_B - pi_A)`

  where `F` is the futures price and `pi` the CRR auction price of a node. G > 0 means futures value the path more than
  the auction did, so the CRR was cheap relative to futures.

Day-ahead and real-time prices are treated as equivalent.

## Contents

| File | What it is |
|---|---|
| `analysis.py` | The whole analysis, from the raw files to the figures and tables |
| `outputs/figures/final/` | The node-gap chart and the three pair-gap heatmaps |

The raw data is not included.

## Method

1. **Data.** Nodal Exchange ERCOT monthly futures settlements, ERCOT monthly CRR auction results (October 2023 to
   December 2025) and the ERCOT auction calendar.
2. **Futures price for an auction.** The last settlement on or before the auction's bid-close date. CRR blocks map to
   futures blocks: PeakWD to 5x16, PeakWE to 2x16, Off-peak to 7x8. The 25 auctions from December 2023 to
   December 2025 have futures data; the first two auctions come before the futures data starts.
3. **CRR price per node.** Cleared obligation paths only (Bid24Hour = No). One price per node is solved from all
   cleared path prices by least squares, with HB_NORTH fixed at 0; every path fits to within $0.00001/MWh.
4. **Node gaps.** `g_n = (F_n - F_HB_NORTH) - (pi_n - pi_HB_NORTH)`. Every pair gap is a difference of node gaps,
   `G(A->B) = g_B - g_A`, so testing nodes counts each effect once instead of once per pair it appears in.
5. **Tests.** H0: mean gap = 0 over the 25 auctions. Newey-West t-statistics (2 lags), Bonferroni correction within
   each block (17 PeakWD, 10 PeakWE and 10 Off-peak node tests; 153, 55 and 55 pair tests).
6. **Regressions.** Node gap on log(number of auction account holders at the node), log(1 + futures open interest) and
   log(MWh per award), with node fixed effects and standard errors clustered by month. Model A uses all nodes, Model B
   only the Bonferroni-significant ones. The mean squared gap is then split into a common level, differences between
   nodes, the factors and a residual.

## Results

### Node gaps

![Mean node gap by block](outputs/figures/final/node_gaps.png)

Mean gap relative to HB_NORTH, with Bonferroni-adjusted Newey-West intervals. Blue: significant at 5% after the
correction. Twelve node-blocks are significant:

| Block | Node | Mean gap ($/MWh) | Bonferroni interval | Months with the same sign |
|---|---|---:|---|---:|
| PeakWD | LZ_WEST | 9.76 | [2.94, 16.59] | 80% |
| PeakWD | LZ_CPS | -2.49 | [-4.95, -0.02] | 76% |
| PeakWE | LZ_HOUSTON | 1.46 | [0.04, 2.88] | 72% |
| PeakWE | LZ_NORTH | 1.16 | [0.07, 2.26] | 76% |
| PeakWE | HB_SOUTH | -2.96 | [-5.06, -0.86] | 80% |
| PeakWE | LZ_WEST | -8.16 | [-15.42, -0.90] | 80% |
| Off-peak | LZ_WEST | 9.69 | [6.01, 13.37] | 92% |
| Off-peak | SSPURT_WIND1 | 6.68 | [3.62, 9.75] | 96% |
| Off-peak | HB_PAN | 6.36 | [3.36, 9.36] | 96% |
| Off-peak | WAKEWE_ALL | 5.19 | [2.31, 8.06] | 92% |
| Off-peak | LZ_SOUTH | 2.11 | [0.15, 4.08] | 72% |
| Off-peak | LZ_NORTH | 1.74 | [0.86, 2.62] | 96% |

- Off-peak has the most consistent gaps: six nodes, all positive, with the same sign in 72-96% of months.
- SSPURT_WIND1, HB_PAN and WAKEWE_ALL behave as one effect: their monthly Off-peak gaps are correlated at 0.98-0.999.
- LZ_WEST has the largest gaps and changes sign by block: about +9.7 in PeakWD and Off-peak, -8.2 in PeakWE.

### Pair gaps

| PeakWD | PeakWE | Off-peak |
|---|---|---|
| ![PeakWD](outputs/figures/final/heatmap_peakwd.png) | ![PeakWE](outputs/figures/final/heatmap_peakwe.png) | ![Off-peak](outputs/figures/final/heatmap_offpeak.png) |

Mean gap for each path from source A (row) to sink B (column). Coloured cells are significant after a Bonferroni
correction within the block: 17 of 153 PeakWD pairs, 14 of 55 PeakWE and 32 of 55 Off-peak. Because each pair gap is
the difference of two node gaps, these pairs mostly restate the node effects above: 55 of the 63 include at least one
of the significant nodes.

### What drives the gaps

Share of the mean squared gap among the significant nodes (Model B), in %:

| | PeakWD | PeakWE | Off-peak |
|---|---:|---:|---:|
| Common level | 14.5 | 9.7 | 56.2 |
| Between nodes | 41.1 | 32.6 | 15.1 |
| Factors | 2.5 | 1.9 | 2.2 |
| Residual | 41.9 | 55.9 | 26.5 |

The auction and liquidity factors explain about 2% of the gaps. Most of each gap is a persistent level specific to
the node, or shared across nodes in Off-peak. One factor coefficient survives the Bonferroni correction across the
nine coefficients in a model: log(1 + open interest) in PeakWE, Model A (+0.61, Bonferroni p = 0.04).

### Caveats

- 25 monthly observations per node and block.
- Futures open interest is zero in 59-79% of node-months. In 97% of the location-pair checks, the two locations' daily
  futures price changes were identical on most days in the two weeks before the auction: locations are marked as a
  parent price plus a basis that is updated only occasionally. Futures settlements may be exchange marks rather than
  traded prices.
- No transaction costs, CRR collateral or position limits are modelled.

## Running it

Requires Python 3.10 or later with pandas, numpy, scipy and matplotlib (tested with Python 3.13, pandas 3.0,
numpy 2.5, scipy 1.18 and matplotlib 3.11).

Put the raw files in the folder named by `DATA_DIR` in the Settings section of `analysis.py` (by default
`BCM - Case Study Data Room-selected/`, next to the script):

- `NEX_FUTURES_*.csv`: futures settlements
- `auction_result_YYYYMM.csv`: CRR auction results, one file per delivery month
- `auction_calendar_2018-2028.csv`: auction calendar

Then, from the same folder:

```
python analysis.py                          # every step, in order (about a minute)
python analysis.py pair_tests node_tests    # chosen steps; each needs the outputs of the steps before it
python analysis.py --help                   # list the steps
```

| Step | What it does |
|---|---|
| `inventory` | Checks the raw files against their expected format |
| `clean_futures` | Builds a tidy table of monthly futures settlements |
| `auction_dates` | Finds each auction's dates and the futures date used for it |
| `crr_paths` | One price per cleared CRR obligation path |
| `node_prices` | One CRR price per node, relative to HB_NORTH |
| `futures_panel` | Futures prices on the futures date; liquidity and stale-price checks |
| `pair_gaps` | Gap for every pair of locations |
| `pair_tests` | t-tests per pair and block |
| `pair_figures` | Ranked significant pairs, heatmaps and gaps over time |
| `node_tests` | Node gaps and t-tests per node and block |
| `regressions` | Factor regressions and the decomposition of the mean squared gap |
| `report_figures` | The figures in `outputs/figures/final/` and the node results table |

Each step writes CSVs and a readable `summary.md` under `outputs/processed_data/`, figures under `outputs/figures/`
and LaTeX tables under `outputs/tables/`. All settings are in the Settings section at the top of `analysis.py`.
