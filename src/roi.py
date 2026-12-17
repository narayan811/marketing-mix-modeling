"""Channel contributions, ROI, marginal ROI, response curves and budget reallocation."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config as C
from .transforms import adstock, hill


def contributions(model, X):
    """Weekly sales attributed to each component: base (intercept + controls) and each channel."""
    parts = X.mul(model.params, axis=1)
    out = pd.DataFrame({ch: parts[ch] for ch in C.CHANNELS})
    out.insert(0, "base", parts.drop(columns=C.CHANNELS).sum(axis=1))
    return out


def channel_sales(spend_by_ch, model, decays, k_abs):
    """Predicted media-driven sales per channel for given spend series."""
    return {ch: float((model.params[ch] * hill(adstock(spend_by_ch[ch], decays[ch]), k_abs[ch])).sum())
            for ch in C.CHANNELS}


def roi_table(df, model, X, decays, k_abs):
    contrib = contributions(model, X)
    spend = {ch: df[f"{ch}_spend"].to_numpy() for ch in C.CHANNELS}
    rows = []
    for ch in C.CHANNELS:
        total_spend = spend[ch].sum()
        # Marginal ROI: extra sales from a 1% increase in this channel's spend, per unit spent.
        bumped = {**spend, ch: spend[ch] * 1.01}
        delta = channel_sales(bumped, model, decays, k_abs)[ch] - channel_sales(spend, model, decays, k_abs)[ch]
        rows.append({
            "channel": ch,
            "spend": total_spend,
            "contribution": contrib[ch].sum(),
            "share_of_sales_pct": contrib[ch].sum() / df["sales"].sum() * 100,
            "roi": contrib[ch].sum() / total_spend,
            "marginal_roi": delta / (0.01 * total_spend),
        })
    return pd.DataFrame(rows)


def response_curves(df, model, decays, k_abs, scales=np.linspace(0, 2.5, 51)):
    """Total media sales per channel when its whole spend plan is scaled by each factor."""
    spend = {ch: df[f"{ch}_spend"].to_numpy() for ch in C.CHANNELS}
    rows = []
    for ch in C.CHANNELS:
        for s in scales:
            sales = channel_sales({**spend, ch: spend[ch] * s}, model, decays, k_abs)[ch]
            rows.append({"channel": ch, "scale": s, "spend": spend[ch].sum() * s, "sales": sales})
    return pd.DataFrame(rows)


def optimise_budget(df, model, decays, k_abs, bounds=(0.5, 1.5)):
    """Re-split the same total budget across channels to maximise media-driven sales.

    Each channel's weekly plan is scaled by a factor (kept within +/-50% so the answer
    stays inside the range of spend the model has actually seen).
    """
    spend = {ch: df[f"{ch}_spend"].to_numpy() for ch in C.CHANNELS}
    totals = np.array([spend[ch].sum() for ch in C.CHANNELS])

    def neg_sales(s):
        plan = {ch: spend[ch] * s[i] for i, ch in enumerate(C.CHANNELS)}
        return -sum(channel_sales(plan, model, decays, k_abs).values())

    budget = {"type": "eq", "fun": lambda s: s @ totals - totals.sum()}
    res = minimize(neg_sales, x0=np.ones(len(totals)), bounds=[bounds] * len(totals),
                   constraints=[budget], method="SLSQP")
    base = -neg_sales(np.ones(len(totals)))
    new = -res.fun
    plan = pd.DataFrame({
        "channel": C.CHANNELS,
        "current_spend": totals,
        "optimal_spend": totals * res.x,
        "change_pct": (res.x - 1) * 100,
    })
    return plan, {"media_sales_current": base, "media_sales_optimal": new,
                  "uplift_pct": (new / base - 1) * 100}
