"""
Fitting functions used across pipeline steps.
"""

import numpy as np
from scipy.special import erf
from scipy.optimize import curve_fit
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Erf-edge fit (Step 2: Vz correction shoulder fitting)
# ---------------------------------------------------------------------------

def erf_edge(x: np.ndarray, A: float, B: float, h: float) -> np.ndarray:
    """
    f(x) = (A / 10.0) * (erf(-B * (x - h)) + 1)

    Models the sharp upper edge of the RefMult distribution.
    A : amplitude (related to total counts)
    B : sharpness of the edge
    h : shoulder position — the key parameter extracted per Vz bin
    """
    return (A / 10.0) * (erf(-B * (x - h)) + 1.0)


def fit_erf_edge(
    counts: np.ndarray,
    bin_centers: np.ndarray,
    fit_range: Tuple[float, float],
    init_h: Optional[float] = None,
) -> dict:
    """
    Fit RefMult distribution with erf_edge in fit_range.

    Parameters
    ----------
    counts      : histogram counts array (same length as bin_centers)
    bin_centers : bin center values
    fit_range   : (refmult_min, refmult_max) window to fit in
    init_h      : initial guess for h; if None, uses midpoint of fit_range

    Returns
    -------
    dict with keys: A, B, h, h_err, success, message
    """
    mask = (bin_centers >= fit_range[0]) & (bin_centers <= fit_range[1])
    x = bin_centers[mask]
    y = counts[mask].astype(float)

    if len(x) < 5 or y.sum() == 0:
        return {"success": False, "message": "insufficient data in fit range",
                "A": np.nan, "B": np.nan, "h": np.nan, "h_err": np.nan}

    if init_h is None:
        init_h = 0.5 * (fit_range[0] + fit_range[1])

    # Initial parameter guesses
    p0 = [y.max() * 10.0, 0.2, init_h]
    bounds = ([0, 0.01, fit_range[0] - 50], [np.inf, 10.0, fit_range[1] + 50])

    try:
        sigma = np.where(y > 0, np.sqrt(y), 1.0)
        popt, pcov = curve_fit(erf_edge, x, y, p0=p0, bounds=bounds,
                               sigma=sigma, absolute_sigma=True,
                               maxfev=5000)
        perr = np.sqrt(np.diag(pcov))
        return {
            "success": True, "message": "ok",
            "A": popt[0], "B": popt[1], "h": popt[2],
            "h_err": perr[2],
        }
    except (RuntimeError, ValueError) as e:
        return {"success": False, "message": str(e),
                "A": np.nan, "B": np.nan, "h": np.nan, "h_err": np.nan}


# ---------------------------------------------------------------------------
# Polynomial (Step 1: pileup band fitting)
# ---------------------------------------------------------------------------

def poly4(x: np.ndarray, a0, a1, a2, a3, a4) -> np.ndarray:
    """4th-degree polynomial."""
    return a0 + a1*x + a2*x**2 + a3*x**3 + a4*x**4


def fit_poly4(
    x: np.ndarray,
    y: np.ndarray,
    yerr: Optional[np.ndarray] = None,
) -> dict:
    """
    Fit y = poly4(x).

    Returns
    -------
    dict with keys: coeffs (shape [5]), cov, success, message
    """
    if len(x) < 6:
        return {"success": False, "message": "too few points",
                "coeffs": np.zeros(5), "cov": np.zeros((5, 5))}
    try:
        sigma = yerr if yerr is not None else None
        popt, pcov = curve_fit(poly4, x, y, sigma=sigma,
                               absolute_sigma=(sigma is not None),
                               maxfev=10000)
        return {"success": True, "message": "ok",
                "coeffs": popt, "cov": pcov}
    except (RuntimeError, ValueError) as e:
        # Fallback to numpy polyfit (no covariance)
        coeffs = np.polyfit(x, y, 4)[::-1]   # ascending order
        return {"success": True, "message": f"fallback polyfit ({e})",
                "coeffs": coeffs, "cov": np.zeros((5, 5))}


def eval_poly4(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Evaluate degree-4 polynomial with coeffs in ascending order."""
    return sum(c * x**i for i, c in enumerate(coeffs))


# ---------------------------------------------------------------------------
# Rational function (Step 4: trigger efficiency weight)
# ---------------------------------------------------------------------------

def trigger_eff_func(x, p0, p1, p2, p3, p4, p5, p6):
    """
    Trigger efficiency correction function (MC/data ratio fit):
      w(x) = p0 + p1/(p2*x+p3) + p4*(p2*x+p3) + p6/(p2*x+p3)^2 + p5*(p2*x+p3)^2

    Following the form from the reference slides (slide 14).
    """
    u = p2 * x + p3
    return p0 + p1/u + p4*u + p6/u**2 + p5*u**2


def fit_trigger_eff(
    x: np.ndarray,
    y: np.ndarray,
    fit_range: Tuple[float, float],
    yerr: Optional[np.ndarray] = None,
) -> dict:
    """
    Fit MC/data ratio with trigger_eff_func in fit_range.

    Returns
    -------
    dict with keys: params (len 7), cov, success, message, chi2_ndf
    """
    mask = (x >= fit_range[0]) & (x <= fit_range[1]) & np.isfinite(y)
    xf, yf = x[mask], y[mask]
    sigma = yerr[mask] if yerr is not None else None

    if len(xf) < 8:
        return {"success": False, "message": "too few points in fit range",
                "params": np.zeros(7), "cov": None, "chi2_ndf": np.nan}

    # Initial guess from slide 14 values
    p0_init = [1.49, -9610, 622, 4102, -1.06e-5, 7.25e-11, 7.59e7]
    bounds = (
        [-np.inf, -np.inf, 0, 0, -np.inf, -np.inf, 0],
        [np.inf, 0, np.inf, np.inf, 0, np.inf, np.inf]
    )

    try:
        popt, pcov = curve_fit(trigger_eff_func, xf, yf, p0=p0_init,
                               sigma=sigma, absolute_sigma=(sigma is not None),
                               bounds=bounds, maxfev=20000)
        residuals = yf - trigger_eff_func(xf, *popt)
        chi2 = np.sum(residuals**2 / np.maximum(yf, 1e-10))
        ndf = len(xf) - 7
        return {"success": True, "message": "ok",
                "params": popt, "cov": pcov,
                "chi2_ndf": chi2 / ndf if ndf > 0 else np.nan}
    except (RuntimeError, ValueError) as e:
        return {"success": False, "message": str(e),
                "params": np.zeros(7), "cov": None, "chi2_ndf": np.nan}


def eval_trigger_eff(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Evaluate trigger efficiency function at x given fitted params."""
    return trigger_eff_func(x, *params)
