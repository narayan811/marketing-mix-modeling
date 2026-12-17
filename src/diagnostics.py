"""Residual and multicollinearity checks run before trusting channel-level results."""
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera


def vif_table(X):
    """Variance Inflation Factor per regressor (constant excluded). >5 is a warning, >10 a problem."""
    cols = [c for c in X.columns if c != "const"]
    return pd.DataFrame({
        "feature": cols,
        "vif": [variance_inflation_factor(X.values, X.columns.get_loc(c)) for c in cols],
    }).sort_values("vif", ascending=False, ignore_index=True)


def residual_tests(model):
    resid = model.resid
    jb_stat, jb_p, skew, kurt = jarque_bera(resid)
    bp_stat, bp_p, _, _ = het_breuschpagan(resid, model.model.exog)
    lb = acorr_ljungbox(resid, lags=[4], return_df=True)
    return {
        "durbin_watson": float(durbin_watson(resid)),
        "jarque_bera_p": float(jb_p),
        "residual_skew": float(skew),
        "residual_kurtosis": float(kurt),
        "breusch_pagan_p": float(bp_p),
        "ljung_box_lag4_p": float(lb["lb_pvalue"].iloc[0]),
    }


def interpret(tests, vif):
    """Plain-English verdict for each check."""
    lines = []
    dw = tests["durbin_watson"]
    lines.append(f"Durbin-Watson {dw:.2f}: "
                 + ("no meaningful autocorrelation (close to 2)" if 1.5 < dw < 2.5
                    else "residuals are autocorrelated"))
    lines.append(f"Ljung-Box (4 lags) p={tests['ljung_box_lag4_p']:.2f}: "
                 + ("no leftover weekly pattern" if tests["ljung_box_lag4_p"] > 0.05
                    else "leftover autocorrelation"))
    lines.append(f"Breusch-Pagan p={tests['breusch_pagan_p']:.2f}: "
                 + ("constant variance (homoscedastic)" if tests["breusch_pagan_p"] > 0.05
                    else "variance changes with fitted values"))
    lines.append(f"Jarque-Bera p={tests['jarque_bera_p']:.2f}: "
                 + ("residuals consistent with normal" if tests["jarque_bera_p"] > 0.05
                    else "residuals not normal"))
    worst = vif.iloc[0]
    lines.append(f"Max VIF {worst['vif']:.1f} ({worst['feature']}): "
                 + ("no harmful multicollinearity" if worst["vif"] < 5
                    else "moderate multicollinearity" if worst["vif"] < 10
                    else "severe multicollinearity"))
    return lines
