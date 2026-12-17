# Data

Both files are **simulated** and fully reproducible with:

```bash
python -m src.simulate      # or python -m src.run for the whole pipeline
```

| File | What it holds |
|---|---|
| `mmm_weekly.csv` | 104 weeks (Jan 2023 to Dec 2024): `week`, `sales`, spend for `tv`, `search`, `social`, `print` (all in thousands), `promo` flag and `price_index` |
| `true_parameters.json` | The ground truth used to generate sales: each channel's decay, half-saturation point and max effect, plus the true ROI and marginal ROI. The model never reads this file; it is only used to check the results afterwards. |

## How sales are generated

```
sales_t = 500 + 0.8·t + 40·season_t + 35·promo_t − 6·(price_t − 100)
        + Σ_channels  beta_c · Hill( adstock(spend_c, decay_c)_t , half_sat_c )
        + noise_t,     noise ~ Normal(0, 8)
```

| Channel | Spend pattern | True decay | Half-saturation | Max weekly effect |
|---|---|---|---|---|
| TV | flights: 3-6 weeks on air, 2-5 weeks dark, heavier in Q4 | 0.7 | 60 | 120 |
| Paid search | always on, slightly higher in Q4 | 0.2 | 25 | 80 |
| Social | always on, large week-to-week swings | 0.4 | 20 | 45 |
| Print | about 40% of weeks | 0.3 | 30 | 20 |

Settings live in [`src/config.py`](../src/config.py); change the seed or parameters there to try other scenarios.
