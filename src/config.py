"""Paths, simulation settings and modelling grids used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "mmm_weekly.csv"
TRUTH_PATH = ROOT / "data" / "true_parameters.json"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

RANDOM_STATE = 42

# ---- Simulation -----------------------------------------------------------
N_WEEKS = 104                      # 2 years of weekly data
START_DATE = "2023-01-02"          # first Monday of 2023
CHANNELS = ["tv", "search", "social", "print"]
CHANNEL_LABELS = {"tv": "TV", "search": "Paid search", "social": "Social", "print": "Print"}

# Ground truth used to generate sales. The model never sees these values; they are
# only used afterwards to check how well the fitted model recovers them.
#   decay      geometric adstock carry-over (share of last week's effect that remains)
#   half_sat   adstocked spend (in thousands) at which the channel reaches half its max effect
#   beta       max weekly sales (in thousands) the channel can drive when fully saturated
#   mean_spend average weekly spend (thousands)
TRUE_PARAMS = {
    "tv":     {"decay": 0.70, "half_sat": 60.0, "beta": 120.0, "mean_spend": 40.0},
    "search": {"decay": 0.20, "half_sat": 25.0, "beta": 80.0,  "mean_spend": 20.0},
    "social": {"decay": 0.40, "half_sat": 20.0, "beta": 45.0,  "mean_spend": 15.0},
    "print":  {"decay": 0.30, "half_sat": 30.0, "beta": 20.0,  "mean_spend": 8.0},
}
BASE_SALES = 500.0                 # weekly baseline sales (thousands)
TREND_PER_WEEK = 0.8               # organic growth
SEASON_AMPLITUDE = 40.0            # yearly seasonality (peaks in Q4)
PROMO_LIFT = 35.0                  # lift in promotion weeks
PRICE_ELASTICITY = -6.0            # sales change per 1% price index move
NOISE_SD = 8.0

# ---- Modelling ------------------------------------------------------------
DECAY_GRID = [round(0.1 * i, 1) for i in range(0, 10)]           # 0.0 ... 0.9
# Half-saturation point, as a multiple of the channel's mean adstocked spend. Values below
# 0.5 would mean the channel sits on the flat part of its curve almost every week, which
# makes its effect indistinguishable from the intercept, so the grid starts at 0.5.
HALF_SAT_GRID = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
CONTROLS = ["trend", "season_sin", "season_cos", "promo", "price_index"]
HOLDOUT_WEEKS = 13                 # last quarter held out to check forecasts
