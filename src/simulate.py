"""Simulate 2 years of weekly sales and multi-channel marketing spend.

Sales are built from a known baseline (trend, seasonality, promotions, price) plus
media effects that follow adstock and saturation. Because the true parameters are
known, we can later check whether the model recovers them.

Run:  python -m src.simulate
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from .transforms import adstock, hill


def _spend_patterns(rng, n):
    t = np.arange(n)
    q4 = 0.5 * (1 + np.sin(2 * np.pi * (t - 26) / 52))   # 0..1, peaks around Q4

    # TV runs in flights: bursts of 3-6 weeks on air, then 2-5 weeks dark.
    tv = np.zeros(n)
    i = 0
    while i < n:
        on = rng.integers(3, 7)
        tv[i:i + on] = rng.gamma(9, 1, size=min(on, n - i)) * (0.8 + 0.6 * q4[i:i + on])
        i += on + rng.integers(2, 6)
    # Search is always on and leans into high-demand weeks.
    search = rng.gamma(6, 1, size=n) * (0.9 + 0.2 * q4)
    # Social is always on but swings a lot week to week (campaign pushes).
    social = rng.gamma(2.5, 1, size=n)
    # Print is occasional (about 40% of weeks).
    print_ = rng.gamma(4, 1, size=n) * (rng.random(n) < 0.4)

    raw = {"tv": tv, "search": search, "social": social, "print": print_}
    # Rescale each channel to its target average weekly spend (in thousands).
    return {ch: x * C.TRUE_PARAMS[ch]["mean_spend"] / x.mean() for ch, x in raw.items()}


def true_media_sales(spend_by_ch):
    """Total media-driven sales under the TRUE parameters (for validating recommendations)."""
    total = 0.0
    for ch in C.CHANNELS:
        p = C.TRUE_PARAMS[ch]
        total += (p["beta"] * hill(adstock(spend_by_ch[ch], p["decay"]), p["half_sat"])).sum()
    return float(total)


def _true_marginal_roi(spend, p):
    """Extra sales per unit of spend from a 1% increase in the whole spend plan."""
    def sales(x):
        return (p["beta"] * hill(adstock(x, p["decay"]), p["half_sat"])).sum()
    return float((sales(spend * 1.01) - sales(spend)) / (0.01 * spend.sum()))


def simulate(seed=C.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = C.N_WEEKS
    t = np.arange(n)
    dates = pd.date_range(C.START_DATE, periods=n, freq="W-MON")

    spend = _spend_patterns(rng, n)
    promo = (rng.random(n) < 0.12).astype(int)
    price_index = 100 + np.cumsum(rng.normal(0, 0.6, n)) - 2.5 * promo
    season = C.SEASON_AMPLITUDE * np.sin(2 * np.pi * (t - 26) / 52)  # peaks in Q4

    baseline = (C.BASE_SALES + C.TREND_PER_WEEK * t + season
                + C.PROMO_LIFT * promo + C.PRICE_ELASTICITY * (price_index - 100))
    contributions = {}
    for ch in C.CHANNELS:
        p = C.TRUE_PARAMS[ch]
        contributions[ch] = p["beta"] * hill(adstock(spend[ch], p["decay"]), p["half_sat"])
    noise = rng.normal(0, C.NOISE_SD, n)
    sales = baseline + sum(contributions.values()) + noise

    df = pd.DataFrame({"week": dates, "sales": sales.round(2)})
    for ch in C.CHANNELS:
        df[f"{ch}_spend"] = spend[ch].round(2)
    df["promo"] = promo
    df["price_index"] = price_index.round(2)

    truth = {
        "params": C.TRUE_PARAMS,
        "base_sales": C.BASE_SALES,
        "noise_sd": C.NOISE_SD,
        "media_contribution_total": {ch: float(contributions[ch].sum()) for ch in C.CHANNELS},
        "roi": {ch: float(contributions[ch].sum() / spend[ch].sum()) for ch in C.CHANNELS},
        "marginal_roi": {ch: _true_marginal_roi(spend[ch], C.TRUE_PARAMS[ch]) for ch in C.CHANNELS},
    }
    return df, truth


def main():
    df, truth = simulate()
    C.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.DATA_PATH, index=False)
    C.TRUTH_PATH.write_text(json.dumps(truth, indent=2))
    print(f"Saved {len(df)} weeks to {C.DATA_PATH.relative_to(C.ROOT)}")
    print(df.describe().round(1).T[["mean", "std", "min", "max"]])
    print("True ROI (sales per unit spend):", {k: round(v, 2) for k, v in truth["roi"].items()})


if __name__ == "__main__":
    main()
