"""End-to-end pipeline: simulate -> grid search -> fit -> diagnose -> ROI -> figures.

Run:  python -m src.run
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from . import diagnostics as D
from . import model as M
from . import plots as P
from . import roi as R
from .simulate import main as simulate_main, true_media_sales


def main():
    simulate_main()
    truth = json.loads(C.TRUTH_PATH.read_text())
    df = M.load_data()
    train = np.arange(len(df)) < len(df) - C.HOLDOUT_WEEKS

    # 1. Adstock: joint grid search over channel decay rates (linear media effect).
    ad_decays, ad_table = M.grid_search_adstock(df)
    # 2. Adstock + saturation: coordinate grid search over (decay, half-saturation).
    decays, half, sat_history = M.grid_search_saturation(df, ad_decays)
    print("Adstock-only decays:", ad_decays)
    print("Final decays:", decays, "half-saturation (x mean adstock):", half)

    results = {
        "Raw spend (baseline)": M.evaluate(df),
        "+ Adstock": M.evaluate(df, ad_decays),
        "+ Adstock + saturation": M.evaluate(df, decays, half),
    }
    comp = pd.DataFrame(results).T
    print(comp.round(3))

    # 3. Diagnostics on the training fit.
    train_model, X_train_all, _ = M.fit(df, decays, half, rows=train)
    tests = D.residual_tests(train_model)
    vif = D.vif_table(X_train_all.loc[train])
    verdicts = D.interpret(tests, vif)
    print("\n".join(verdicts))

    # 4. Final model on all 104 weeks for attribution and ROI.
    final, X, k_abs = M.fit(df, decays, half)
    contrib = R.contributions(final, X)
    roi = R.roi_table(df, final, X, decays, k_abs)
    curves = R.response_curves(df, final, decays, k_abs)
    plan, budget = R.optimise_budget(df, final, decays, k_abs)
    # Check the recommendation against the ground truth the model never saw.
    cur_plan = {ch: df[f"{ch}_spend"].to_numpy() for ch in C.CHANNELS}
    scale = dict(zip(plan["channel"], plan["optimal_spend"] / plan["current_spend"]))
    new_plan = {ch: cur_plan[ch] * scale[ch] for ch in C.CHANNELS}
    budget["true_uplift_pct"] = (true_media_sales(new_plan) / true_media_sales(cur_plan) - 1) * 100
    print(roi.round(2))
    print(plan.round(1), budget)

    # 5. Save outputs.
    C.REPORTS.mkdir(exist_ok=True)
    comp.to_csv(C.REPORTS / "model_comparison.csv")
    roi.assign(true_roi=roi["channel"].map(truth["roi"]),
               true_marginal_roi=roi["channel"].map(truth["marginal_roi"])).to_csv(C.REPORTS / "channel_roi.csv", index=False)
    plan.to_csv(C.REPORTS / "budget_plan.csv", index=False)
    vif.to_csv(C.REPORTS / "vif.csv", index=False)
    (C.REPORTS / "model_summary.txt").write_text(final.summary().as_text())
    metrics = {
        "model_comparison": {k: {m: round(float(v), 4) for m, v in r.items()} for k, r in results.items()},
        "chosen_decay": decays,
        "true_decay": {ch: truth["params"][ch]["decay"] for ch in C.CHANNELS},
        "half_saturation_multiple": half,
        "half_saturation_abs": {k: round(float(v), 2) for k, v in k_abs.items()},
        "final_model": {"r2": round(final.rsquared, 4), "adj_r2": round(final.rsquared_adj, 4)},
        "diagnostics": {k: round(v, 4) for k, v in tests.items()},
        "diagnostic_verdicts": verdicts,
        "max_vif": round(float(vif["vif"].max()), 2),
        "budget": {k: round(float(v), 2) for k, v in budget.items()},
    }
    (C.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 6. Figures.
    profile = M.decay_profile(df, decays, half)
    P.spend_and_sales(df)
    P.correlation(df)
    P.decay_grid(profile, decays, truth["params"])
    P.model_comparison(results)
    train_pred = train_model.predict(X_train_all)
    P.actual_vs_fitted(df, train_pred, int(train.sum()))
    P.decomposition(df, contrib)
    P.roi_bars(roi, truth["roi"])
    P.response_curves(curves, roi)
    P.residuals(train_model, df)
    P.vif(vif)
    P.budget(plan, budget)
    print(f"Figures saved to {C.FIGURES.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
