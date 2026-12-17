# Marketing Mix Modeling: Adstock, Saturation and Channel ROI

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![statsmodels](https://img.shields.io/badge/statsmodels-OLS-4051b5)
![pandas](https://img.shields.io/badge/pandas-data-150458)
![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)

How much did each marketing channel really add to sales, and where should the next rupee go?
This project builds a **Marketing Mix Model (MMM)** on 2 years of simulated weekly sales and
spend across TV, paid search, social and print. It finds each channel's carry-over effect with a
**grid search over adstock decay rates**, adds a **saturation curve** for diminishing returns,
checks the model with **residual and multicollinearity diagnostics**, and only then reads off
**channel ROI** and a budget re-split.

Because the data is simulated, the true answer is known. That makes it possible to check not only
how well the model fits, but whether it gets the *right* answer.

**Result:** adding adstock and saturation lifts adjusted R² from **0.935 to 0.984** and cuts
13-week holdout forecast error (MAPE) from **1.62% to 0.91%**. The grid search recovers the true
decay rate exactly for TV (0.7) and paid search (0.2). All diagnostics pass (Durbin-Watson 1.95,
max VIF 2.2). Channel ROI is ranked in the right order (TV ≥ search > social > print), but the
model understates the three larger channels and overstates print, a useful reminder of what MMM
can and can't tell you.

---

## Business problem

A brand spends across several channels at once, so sales can't be credited to any one of them by
looking at a single chart. Two things make it harder:

1. **Carry-over (adstock).** A TV ad seen this week still nudges sales next week and the week after.
2. **Diminishing returns (saturation).** Doubling spend rarely doubles sales; each extra rupee buys less.

A model that ignores these will credit the wrong channel and point the budget the wrong way.

## Data

Two years (104 weeks) of **simulated** weekly data, as in the original project. Sales are built from
a baseline (trend, Q4 seasonality, promotions, price) plus media effects that follow adstock and
saturation, with random noise. Details and the generating formula are in
[`data/README.md`](data/README.md).

![Weekly sales and spend](reports/figures/spend_and_sales.png)

## Method

```
spend  ──►  adstock (decay grid search)  ──►  Hill saturation  ──►  OLS with controls
                                                                     (trend, season, promo, price)
       ──►  diagnostics  ──►  contributions, ROI, marginal ROI  ──►  budget re-split
```

| Step | What it does | Where |
|---|---|---|
| **Adstock** | `a_t = spend_t + decay · a_(t-1)`: part of each week's effect carries into the next | [`src/transforms.py`](src/transforms.py) |
| **Decay grid search** | Tries every combination of decay rates 0.0 to 0.9 across the 4 channels (10,000 models) and keeps the best training fit, instead of assuming one fixed value for all | [`src/model.py`](src/model.py) |
| **Saturation** | Hill curve `x / (x + k)`: response flattens as adstocked spend passes the half-saturation point `k`. `k` and decay are searched together, one channel at a time, until nothing changes | [`src/model.py`](src/model.py) |
| **Model** | OLS (statsmodels) with trend, yearly seasonality, promotion flag and price index as controls. Fit on the first 91 weeks, last 13 weeks held out | [`src/model.py`](src/model.py) |
| **Diagnostics** | Durbin-Watson, Ljung-Box, Breusch-Pagan, Jarque-Bera, Q-Q plot, residual ACF and VIF | [`src/diagnostics.py`](src/diagnostics.py) |
| **ROI** | Contribution ÷ spend per channel, marginal ROI from a 1% spend bump, response curves and a constrained budget optimiser (±50% per channel, same total) | [`src/roi.py`](src/roi.py) |

## Results

### 1. Adstock and saturation improve the fit

| Model | Adj. R² (train) | AIC | Holdout MAPE | Holdout RMSE |
|---|---|---|---|---|
| Raw spend (baseline) | 0.935 | 743.8 | 1.62% | 15.5 |
| + Adstock (grid-searched decays) | 0.969 | 676.6 | 1.45% | 15.3 |
| **+ Adstock + saturation** | **0.984** | **616.2** | **0.91%** | **9.0** |

![Model comparison](reports/figures/model_comparison.png)

![Actual vs predicted](reports/figures/actual_vs_fitted.png)

### 2. Grid search finds the carry-over

Each panel shows how training R² changes as one channel's decay moves while the others stay at
their best values.

![Adstock grid search](reports/figures/adstock_grid_search.png)

| Channel | Chosen decay | True decay |
|---|---|---|
| TV | **0.7** | 0.7 |
| Paid search | **0.2** | 0.2 |
| Social | 0.0 | 0.4 |
| Print | 0.6 | 0.3 |

The two biggest channels are recovered exactly. Social and print move sales by only a few
thousand a week, close to the noise level, so their curves are almost flat and the grid search
can't separate a decay of 0.0 from 0.4 (look at the y-axis: the whole social panel spans 0.005 R²).

### 3. Diagnostics pass before anything is interpreted

| Check | Result | Verdict |
|---|---|---|
| Durbin-Watson | 1.95 | No autocorrelation (close to 2) |
| Ljung-Box, 4 lags | p = 0.20 | No leftover weekly pattern |
| Breusch-Pagan | p = 0.92 | Constant variance |
| Jarque-Bera | p = 0.72 | Residuals consistent with normal |
| Max VIF | 2.2 (price index); media 1.08 to 1.10 | No harmful multicollinearity |

![Residual diagnostics](reports/figures/residual_diagnostics.png)

![VIF](reports/figures/vif.png)

The control effects also come back close to their true values: trend +0.83 per week (true 0.8),
promotion +38 (true 35), price −6.9 per index point (true −6).

### 4. What each channel contributed

![Sales decomposition](reports/figures/sales_decomposition.png)

| Channel | 2-year spend | Sales driven | ROI (model) | ROI (true) | Marginal ROI (model) | Marginal ROI (true) |
|---|---|---|---|---|---|---|
| TV | 4,160 | 7,145 | **1.72** | 1.94 | 0.59 | 0.63 |
| Paid search | 2,080 | 3,493 | **1.68** | 1.94 | 1.24 | 0.97 |
| Social | 1,560 | 1,727 | **1.11** | 1.61 | 0.38 | 0.72 |
| Print | 832 | 685 | **0.82** | 0.55 | 0.58 | 0.35 |

*All money in thousands. ROI = sales driven per unit of spend over the 2 years. Marginal ROI = extra
sales per unit from the next 1% of spend.*

![Channel ROI](reports/figures/channel_roi.png)

![Response curves](reports/figures/response_curves.png)

- **TV and paid search earn the most per rupee** (ROI about 1.7), and the model ranks the channels
  in the true order.
- **Average ROI and marginal ROI tell different stories.** TV's average return is high, but it is
  well up its saturation curve, so the *next* rupee returns only about 0.6. Paid search has the
  most headroom, in the model (1.24) and in truth (0.97).
- **Print does not pay back** (ROI below 1 in both model and truth).

### 5. Budget re-split, and a reality check

Keeping the total budget fixed and allowing each channel to move ±50%, the optimiser moves money
from social, print and TV into paid search.

![Budget reallocation](reports/figures/budget_reallocation.png)

The model predicts **+4.4%** more media-driven sales. Run through the *true* simulation, the same
plan gives only **+0.2%**. The direction (more search, less print) is right, but the model
understates social's marginal return, so it cuts social too hard and overstates the gain.

**Takeaway:** MMM is good at ranking channels and spotting saturation, but its precise ROI numbers
for small channels are uncertain. A recommendation like this should be rolled out gradually or
tested (for example with a geo-holdout experiment) rather than applied in one step.

## Limitations

- **Simulated data.** Real data brings messier issues: correlated channel plans, missing
  competitor and macro data, and fewer clean spend swings.
- **Small channels are hard to identify.** With 104 weekly points, channels that move sales by only
  a few percent sit close to the noise level.
- **Grid search, not full optimisation.** The saturation search is coordinate-wise (one channel at a
  time) because a full joint grid would need 24 million fits; it can stop at a local best.
- **No uncertainty bands on ROI.** A Bayesian MMM (priors on decay and saturation) would give
  credible intervals and help with the weakly identified channels.

## Project structure

```
marketing-mix-modeling/
├── data/
│   ├── README.md              # how the data is generated
│   ├── mmm_weekly.csv         # 104 weeks of simulated sales, spend and controls
│   └── true_parameters.json   # ground truth, used only to check results
├── reports/
│   ├── figures/               # all charts in this README
│   ├── metrics.json           # fit, decays, diagnostics, budget results
│   ├── model_comparison.csv
│   ├── channel_roi.csv
│   ├── budget_plan.csv
│   ├── vif.csv
│   └── model_summary.txt      # full statsmodels OLS summary
└── src/
    ├── config.py              # simulation settings and search grids
    ├── simulate.py            # data generator
    ├── transforms.py          # adstock and Hill saturation
    ├── model.py               # grid searches, OLS fit and holdout evaluation
    ├── diagnostics.py         # residual tests and VIF
    ├── roi.py                 # contributions, ROI, response curves, budget optimiser
    ├── plots.py               # figures
    └── run.py                 # end-to-end pipeline
```

## How to run

```bash
git clone https://github.com/narayan811/marketing-mix-modeling.git
cd marketing-mix-modeling
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.run          # simulates data, fits all models, writes reports/ and figures (a few seconds)
```

## Tech stack

Python · pandas · NumPy · statsmodels (OLS, diagnostics) · SciPy (budget optimiser) · Matplotlib · Seaborn

## License

[MIT](LICENSE)
