"""Feature building, adstock / saturation grid search and OLS fitting."""
import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config as C
from .transforms import adstock, hill


def load_data():
    df = pd.read_csv(C.DATA_PATH, parse_dates=["week"])
    t = np.arange(len(df))
    df["trend"] = t
    df["season_sin"] = np.sin(2 * np.pi * t / 52)
    df["season_cos"] = np.cos(2 * np.pi * t / 52)
    return df


def media_features(df, decays, half_sats=None, ref_rows=None):
    """Transform each channel's spend.

    decays     {channel: decay}
    half_sats  {channel: multiple of mean adstocked spend}, or None for no saturation
    ref_rows   rows used to compute the mean adstocked spend (training rows), so the
               holdout never leaks into the scaling
    Returns (features DataFrame, {channel: absolute half-saturation point}).
    """
    ref_rows = slice(None) if ref_rows is None else ref_rows
    out, k_abs = {}, {}
    for ch in C.CHANNELS:
        a = adstock(df[f"{ch}_spend"].to_numpy(), decays[ch])
        if half_sats is None:
            out[ch] = a
        else:
            k_abs[ch] = half_sats[ch] * a[ref_rows].mean()
            out[ch] = hill(a, k_abs[ch])
    return pd.DataFrame(out, index=df.index), k_abs


def design(df, media):
    X = pd.concat([df[C.CONTROLS], media], axis=1)
    return sm.add_constant(X, has_constant="add")


def _r2(X, y):
    """Fast R^2 via least squares (used inside the grid search)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))


def _train_rows(df):
    return np.arange(len(df)) < len(df) - C.HOLDOUT_WEEKS


# ---- Grid searches ------------------------------------------------------------------
def grid_search_adstock(df):
    """Joint grid search over every combination of channel decay rates (10^4 fits).

    Returns the best decays and a table of all combinations with their training R^2.
    """
    train = _train_rows(df)
    y = df.loc[train, "sales"].to_numpy()
    base = sm.add_constant(df[C.CONTROLS]).to_numpy()[train]
    stock = {ch: {d: adstock(df[f"{ch}_spend"].to_numpy(), d)[train] for d in C.DECAY_GRID}
             for ch in C.CHANNELS}
    rows = []
    for combo in itertools.product(C.DECAY_GRID, repeat=len(C.CHANNELS)):
        X = np.column_stack([base] + [stock[ch][d] for ch, d in zip(C.CHANNELS, combo)])
        rows.append((*combo, _r2(X, y)))
    table = pd.DataFrame(rows, columns=C.CHANNELS + ["r2"])
    best = table.loc[table["r2"].idxmax()]
    return {ch: float(best[ch]) for ch in C.CHANNELS}, table


def grid_search_saturation(df, start_decays, max_passes=6):
    """Coordinate-wise grid search over (decay, half-saturation) for each channel.

    A full joint grid would need 70^4 = 24M fits, so we start from the adstock-only
    decays and, one channel at a time, try all 70 (decay, half_sat) pairs while
    holding the other channels fixed. Passes repeat until nothing changes.
    """
    train = _train_rows(df)
    y = df.loc[train, "sales"].to_numpy()
    base = sm.add_constant(df[C.CONTROLS]).to_numpy()[train]

    cache = {}

    def feat(ch, d, h):
        key = (ch, d, h)
        if key not in cache:
            a = adstock(df[f"{ch}_spend"].to_numpy(), d)
            cache[key] = hill(a, h * a[train].mean())[train]
        return cache[key]

    decays = dict(start_decays)
    half = {ch: 1.0 for ch in C.CHANNELS}
    history = []
    for _ in range(max_passes):
        changed = False
        for ch in C.CHANNELS:
            best = None
            for d, h in itertools.product(C.DECAY_GRID, C.HALF_SAT_GRID):
                cols = [feat(c, d if c == ch else decays[c], h if c == ch else half[c])
                        for c in C.CHANNELS]
                r2 = _r2(np.column_stack([base] + cols), y)
                if best is None or r2 > best[0] + 1e-12:
                    best = (r2, d, h)
            if (best[1], best[2]) != (decays[ch], half[ch]):
                decays[ch], half[ch] = best[1], best[2]
                changed = True
            history.append({"channel": ch, "decay": best[1], "half_sat_mult": best[2], "r2": best[0]})
        if not changed:
            break
    return decays, half, pd.DataFrame(history)


def decay_profile(df, decays, half_sats=None):
    """Training R^2 as each channel's decay moves across the grid, others held at best."""
    train = _train_rows(df)
    y = df.loc[train, "sales"].to_numpy()
    rows = []
    for ch in C.CHANNELS:
        for d in C.DECAY_GRID:
            trial = {**decays, ch: d}
            media, _ = media_features(df, trial, half_sats, ref_rows=train)
            rows.append({"channel": ch, "decay": d,
                         "r2": _r2(design(df, media).to_numpy()[train], y)})
    return pd.DataFrame(rows)


# ---- Fitting and evaluation ------------------------------------------------------------
def fit(df, decays=None, half_sats=None, rows=None):
    """Fit OLS. decays=None gives the raw-spend baseline (no adstock, no saturation)."""
    rows = np.ones(len(df), bool) if rows is None else rows
    if decays is None:
        media = df[[f"{ch}_spend" for ch in C.CHANNELS]].copy()
        media.columns = C.CHANNELS
        k_abs = {}
    else:
        media, k_abs = media_features(df, decays, half_sats, ref_rows=rows)
    X = design(df, media)
    model = sm.OLS(df.loc[rows, "sales"], X.loc[rows]).fit()
    return model, X, k_abs


def evaluate(df, decays=None, half_sats=None):
    """Fit on training weeks, score in-sample fit and the 13-week holdout."""
    train = _train_rows(df)
    model, X, _ = fit(df, decays, half_sats, rows=train)
    pred = model.predict(X)
    y = df["sales"]
    hold = ~train
    err = y[hold] - pred[hold]
    return {
        "r2_train": model.rsquared,
        "adj_r2_train": model.rsquared_adj,
        "aic": model.aic,
        "holdout_mape_pct": float((err.abs() / y[hold]).mean() * 100),
        "holdout_rmse": float(np.sqrt((err**2).mean())),
        "holdout_r2": float(1 - (err**2).sum() / ((y[hold] - y[hold].mean()) ** 2).sum()),
    }
