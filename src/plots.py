"""Figures for the README (static PNGs)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from . import config as C

COLORS = {"tv": "#257de0", "search": "#f47230", "social": "#00b894", "print": "#f2a600",
          "base": "#c9c9c9"}
INK, INK2 = "#191919", "#666666"
L = {**C.CHANNEL_LABELS, "price_index": "Price index", "promo": "Promotion", "trend": "Trend",
     "season_sin": "Season (sin)", "season_cos": "Season (cos)"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "font.size": 10,
    "legend.frameon": False, "axes.axisbelow": True,
})


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / name)
    plt.close(fig)


def spend_and_sales(df):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.3]})
    axes[0].plot(df["week"], df["sales"], color=INK, lw=2)
    promo = df[df["promo"] == 1]
    axes[0].scatter(promo["week"], promo["sales"], s=30, color=COLORS["print"], zorder=3,
                    edgecolor="white", linewidth=1.5, label="Promotion week")
    axes[0].set_ylabel("Sales (thousands)")
    axes[0].set_title("Weekly sales: trend, Q4 seasonality and promotion spikes (simulated data)", loc="left")
    axes[0].legend(loc="upper left")
    bottom = np.zeros(len(df))
    for ch in C.CHANNELS:
        axes[1].bar(df["week"], df[f"{ch}_spend"], bottom=bottom, width=5.5, color=COLORS[ch],
                    label=L[ch], edgecolor="white", linewidth=0.5)
        bottom += df[f"{ch}_spend"].to_numpy()
    axes[1].set_ylabel("Spend (thousands)")
    axes[1].set_title("Weekly media spend by channel: TV runs in flights, search is always on", loc="left")
    axes[1].legend(ncol=4, loc="upper left")
    _save(fig, "spend_and_sales.png")


def correlation(df):
    cols = [f"{ch}_spend" for ch in C.CHANNELS] + ["promo", "price_index", "sales"]
    corr = df[cols].corr()
    corr.index = corr.columns = [L.get(c.replace("_spend", ""), c) for c in cols]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                linewidths=2, linecolor="white", cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Correlation of spend, controls and sales", loc="left")
    _save(fig, "correlation_heatmap.png")


def decay_grid(profile, chosen, truth):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=False)
    for ax, ch in zip(axes, C.CHANNELS):
        p = profile[profile["channel"] == ch]
        ax.plot(p["decay"], p["r2"], color=COLORS[ch], lw=2, marker="o", ms=5)
        ax.axvline(chosen[ch], color=INK, lw=1, ls="--")
        ax.axvline(truth[ch]["decay"], color=INK2, lw=1, ls=":")
        ax.set_title(f"{L[ch]}: best {chosen[ch]:.1f} (true {truth[ch]['decay']:.1f})",
                     loc="left", fontsize=10.5)
        ax.set_xlabel("Adstock decay rate")
        ax.set_xticks(np.arange(0, 1, 0.2))
    axes[0].set_ylabel("Training R²")
    fig.suptitle("Grid search over each channel's decay rate (dashed = chosen, dotted = true value)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "adstock_grid_search.png")


def model_comparison(results):
    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    vals = [results[n]["adj_r2_train"] for n in names]
    axes[0].barh(names, vals, color=["#c9c9c9", "#84b9f3", "#257de0"], height=0.55)
    for i, v in enumerate(vals):
        axes[0].text(v + 0.001, i, f"{v:.3f}", va="center", color=INK)
    axes[0].set_xlim(min(vals) - 0.03, 1.0)
    axes[0].set_title("Adjusted R² (training, 91 weeks)", loc="left")
    axes[0].invert_yaxis()
    vals = [results[n]["holdout_mape_pct"] for n in names]
    axes[1].barh(names, vals, color=["#c9c9c9", "#84b9f3", "#257de0"], height=0.55)
    for i, v in enumerate(vals):
        axes[1].text(v + 0.03, i, f"{v:.2f}%", va="center", color=INK)
    axes[1].set_title("Forecast error, MAPE (13-week holdout)", loc="left")
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(vals) * 1.25)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "model_comparison.png")


def actual_vs_fitted(df, fitted, holdout_start):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(df["week"], df["sales"], color=INK, lw=2, label="Actual")
    ax.plot(df["week"], fitted, color=COLORS["tv"], lw=2, ls="--", label="Model")
    ax.axvspan(df["week"].iloc[holdout_start], df["week"].iloc[-1], color="#f2f2f2", zorder=0)
    ax.text(df["week"].iloc[holdout_start], ax.get_ylim()[1], "  holdout", va="top", color=INK2)
    ax.set_ylabel("Sales (thousands)")
    ax.set_title("Actual vs predicted weekly sales (fit on first 91 weeks, last 13 held out)", loc="left")
    ax.legend(loc="upper left", ncol=2)
    _save(fig, "actual_vs_fitted.png")


def decomposition(df, contrib):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    parts = [contrib["base"]] + [contrib[ch] for ch in C.CHANNELS]
    ax.stackplot(df["week"], *parts, colors=[COLORS["base"]] + [COLORS[c] for c in C.CHANNELS],
                 labels=["Base (trend, season, price, promo)"] + [L[c] for c in C.CHANNELS],
                 edgecolor="white", linewidth=0.6)
    ax.plot(df["week"], df["sales"], color=INK, lw=1.5, label="Actual sales")
    lo = contrib["base"].min() * 0.9
    ax.set_ylim(lo, None)
    ax.set_ylabel("Sales (thousands)")
    ax.set_title("Sales decomposition: what each channel added on top of the base (y-axis starts at "
                 f"{lo:.0f})", loc="left")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=9)
    _save(fig, "sales_decomposition.png")


def roi_bars(roi, truth_roi):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(roi))
    ax.bar(x - 0.2, roi["roi"], width=0.38, color=[COLORS[c] for c in roi["channel"]], label="Model ROI")
    ax.bar(x + 0.2, [truth_roi[c] for c in roi["channel"]], width=0.38, color="white",
           edgecolor=[COLORS[c] for c in roi["channel"]], linewidth=2, label="True ROI")
    ax.bar(x - 0.2, roi["marginal_roi"], width=0.12, color=INK, label="Model marginal ROI")
    for i, r in roi.iterrows():
        ax.text(i - 0.2, r["roi"] + 0.05, f"{r['roi']:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, [L[c] for c in roi["channel"]])
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.set_ylabel("Sales per unit of spend")
    ax.set_title("Channel ROI: model estimate vs ground truth (dotted line = break-even)", loc="left")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    _save(fig, "channel_roi.png")


def response_curves(curves, roi):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for ch in C.CHANNELS:
        c = curves[curves["channel"] == ch]
        ax.plot(c["spend"], c["sales"], color=COLORS[ch], lw=2)
        cur = c.iloc[(c["scale"] - 1).abs().argmin()]
        ax.scatter(cur["spend"], cur["sales"], s=60, color=COLORS[ch], edgecolor="white",
                   linewidth=2, zorder=3)
        end = c.iloc[-1]
        ax.text(end["spend"], end["sales"], f"  {L[ch]}", va="center", color=INK)
    ax.set_xlabel("Total 2-year spend (thousands)")
    ax.set_ylabel("Sales driven (thousands)")
    ax.set_title("Response curves: diminishing returns per channel (dot = current spend)", loc="left")
    ax.set_xlim(0, curves["spend"].max() * 1.15)
    _save(fig, "response_curves.png")


def residuals(model, df):
    resid = model.resid
    fitted = model.fittedvalues
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=18, color=COLORS["tv"], alpha=0.8)
    ax.axhline(0, color=INK2, lw=1)
    ax.set(xlabel="Fitted sales", ylabel="Residual", title="Residuals vs fitted")
    ax = axes[0, 1]
    ax.plot(df["week"].iloc[: len(resid)], resid, color=COLORS["tv"], lw=1.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set(ylabel="Residual", title="Residuals over time")
    ax.tick_params(axis="x", rotation=30)
    ax = axes[1, 0]
    (osm, osr), (slope, inter, _) = stats.probplot(resid, dist="norm")
    ax.scatter(osm, osr, s=18, color=COLORS["tv"])
    ax.plot(osm, slope * np.array(osm) + inter, color=INK2, lw=1)
    ax.set(xlabel="Theoretical quantiles", ylabel="Residual quantiles", title="Normal Q-Q")
    ax = axes[1, 1]
    from statsmodels.tsa.stattools import acf
    vals = acf(resid, nlags=12)
    ax.bar(range(1, 13), vals[1:], color=COLORS["tv"], width=0.5)
    band = 1.96 / np.sqrt(len(resid))
    ax.axhspan(-band, band, color="#eeeeee", zorder=0)
    ax.set(xlabel="Lag (weeks)", ylabel="Autocorrelation", title="Residual autocorrelation (band = 95%)")
    for a in axes.flat:
        a.title.set_position((0, 1))
        a.title.set_ha("left")
    fig.tight_layout()
    _save(fig, "residual_diagnostics.png")


def vif(vif_df):
    v = vif_df.copy()
    v["label"] = v["feature"].map(lambda f: L.get(f, f))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(v["label"], v["vif"], color=["#257de0" if f in C.CHANNELS else "#c9c9c9" for f in v["feature"]],
            height=0.6)
    ax.axvline(5, color="#f18a59", lw=1.2, ls="--")
    ax.text(4.95, 0, "VIF 5 warning line ", color=INK2, va="center", ha="right")
    ax.set_xlim(0, 5.5)
    for i, val in enumerate(v["vif"]):
        ax.text(val + 0.05, i, f"{val:.2f}", va="center", color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Variance Inflation Factor")
    ax.set_title("Multicollinearity check (blue = media channels)", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, "vif.png")


def budget(plan, summary):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(plan))
    ax.barh(y + 0.2, plan["current_spend"], height=0.38, color="#c9c9c9", label="Current")
    ax.barh(y - 0.2, plan["optimal_spend"], height=0.38, color=[COLORS[c] for c in plan["channel"]],
            label="Recommended")
    for i, r in plan.iterrows():
        ax.text(max(r["current_spend"], r["optimal_spend"]) + 20, i, f"{r['change_pct']:+.0f}%",
                va="center", color=INK)
    ax.set_yticks(y, [L[c] for c in plan["channel"]])
    ax.invert_yaxis()
    ax.set_xlabel("Total 2-year spend (thousands)")
    ax.set_title(f"Same budget, re-split: model predicts +{summary['uplift_pct']:.1f}% media-driven sales\n"
                 f"(checked against the true simulation: +{summary['true_uplift_pct']:.1f}%)", loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    _save(fig, "budget_reallocation.png")
