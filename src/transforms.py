"""Media transformations: geometric adstock (carry-over) and Hill saturation."""
import numpy as np


def adstock(spend, decay):
    """Geometric adstock: a_t = x_t + decay * a_{t-1}.

    Part of an ad's effect carries into following weeks. decay=0 means no carry-over;
    decay=0.7 means 70% of last week's adstock remains this week.
    """
    spend = np.asarray(spend, dtype=float)
    out = np.empty_like(spend)
    carry = 0.0
    for t, x in enumerate(spend):
        carry = x + decay * carry
        out[t] = carry
    return out


def hill(x, half_sat, shape=1.0):
    """Hill saturation in [0, 1): reaches 0.5 at x = half_sat, flattens after.

    Captures diminishing returns: each extra rupee buys less response than the one before.
    """
    x = np.asarray(x, dtype=float)
    return x**shape / (x**shape + half_sat**shape)


def hill_derivative(x, half_sat, shape=1.0):
    """d hill / dx, used for marginal ROI."""
    x = np.asarray(x, dtype=float)
    return shape * half_sat**shape * x ** (shape - 1) / (x**shape + half_sat**shape) ** 2
