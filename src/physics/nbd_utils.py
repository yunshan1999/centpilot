"""
Negative Binomial Distribution utilities for pileup rejection and Glauber fitting.

NBD(n; mu, k): P(n) = Gamma(n+k)/(Gamma(k)*n!) * (mu/(mu+k))^n * (k/(mu+k))^k

Parameters
----------
mu : mean (>0)
k  : shape/dispersion (>0); larger k → narrower (approaches Poisson as k→∞)
"""

import numpy as np
from scipy.special import gammaln
from scipy.optimize import curve_fit
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# NBD PMF
# ---------------------------------------------------------------------------

def nbd_pmf(n: np.ndarray, mu: float, k: float) -> np.ndarray:
    """
    Negative binomial PMF evaluated at integer values n.
    Uses log-space for numerical stability.

    numpy parameterization: scipy uses (n=k, p=k/(mu+k))
    """
    n = np.asarray(n, dtype=float)
    if mu <= 0 or k <= 0:
        return np.zeros_like(n)
    log_p = (gammaln(n + k) - gammaln(k) - gammaln(n + 1)
             + n * np.log(mu / (mu + k))
             + k * np.log(k / (mu + k)))
    return np.exp(np.clip(log_p, -500, 0))


def nbd_mode(mu: float, k: float) -> float:
    """Mode of NBD: floor((mu*(k-1)/k + 1)) if k>1, else 0."""
    if k <= 1:
        return 0.0
    return np.floor(mu * (k - 1) / k)


def nbd_variance(mu: float, k: float) -> float:
    """Variance of NBD: mu + mu^2/k."""
    return mu + mu**2 / k


def nbd_std(mu: float, k: float) -> float:
    return np.sqrt(nbd_variance(mu, k))


def nbd_skewness(mu: float, k: float) -> float:
    """Skewness of NBD: (1 + 2*mu/k) / sqrt(mu + mu^2/k)."""
    var = nbd_variance(mu, k)
    return (1.0 + 2.0 * mu / k) / np.sqrt(var)


# ---------------------------------------------------------------------------
# Two-NBD mixture (for pileup slice fitting)
# ---------------------------------------------------------------------------

def two_nbd_pdf(
    x: np.ndarray,
    mu1: float, k1: float, w1: float,
    mu2: float, k2: float,
) -> np.ndarray:
    """
    Mixture of two NBDs:
      P(x) = w1 * NBD(x; mu1, k1) + (1-w1) * NBD(x; mu2, k2)

    Component 1: narrow peak (good events)
    Component 2: broad tail (pileup)
    """
    w1 = np.clip(w1, 0, 1)
    return w1 * nbd_pmf(x, mu1, k1) + (1 - w1) * nbd_pmf(x, mu2, k2)


def fit_two_nbd(
    counts: np.ndarray,
    bin_centers: np.ndarray,
    fit_range: Tuple[int, int],
    init_params: Optional[dict] = None,
) -> dict:
    """
    Fit a RefMult projection (in one TOFMatch slice) with two-NBD mixture.

    Parameters
    ----------
    counts      : histogram counts per bin
    bin_centers : bin center values (integer RefMult)
    fit_range   : (refmult_min, refmult_max) — restrict fit to this window
    init_params : optional dict with keys mu1, k1, w1, mu2, k2

    Returns
    -------
    dict with keys:
        mu, sigma, skewness  — from Component 1 (good events)
        params (5,)          — [mu1, k1, w1, mu2, k2]
        success, message
    """
    mask = (bin_centers >= fit_range[0]) & (bin_centers <= fit_range[1])
    x = bin_centers[mask].astype(float)
    y = counts[mask].astype(float)
    total = y.sum()

    if total < 10 or len(x) < 5:
        return _failed_nbd_result("insufficient counts")

    # Normalize to probability
    y_norm = y / total

    # Initial parameter guesses
    if init_params is not None:
        mu1_0 = init_params.get("mu1", x[np.argmax(y)])
        k1_0  = init_params.get("k1", 2.0)
        w1_0  = init_params.get("w1", 0.8)
        mu2_0 = init_params.get("mu2", mu1_0 * 1.5)
        k2_0  = init_params.get("k2", 0.5)
    else:
        peak_idx = np.argmax(y)
        mu1_0 = x[peak_idx]
        k1_0  = 2.0
        w1_0  = 0.8
        mu2_0 = mu1_0 * 1.5
        k2_0  = 0.5

    p0 = [mu1_0, k1_0, w1_0, mu2_0, k2_0]
    bounds = (
        [0.1, 0.1, 0.0, 0.1, 0.05],
        [1e4, 50., 1.0, 1e4, 5.0],
    )

    def model(x, mu1, k1, w1, mu2, k2):
        return two_nbd_pdf(x, mu1, k1, w1, mu2, k2)

    sigma = np.where(y_norm > 0, np.sqrt(y_norm / total), 1.0 / total)

    try:
        popt, _ = curve_fit(model, x, y_norm, p0=p0, bounds=bounds,
                            sigma=sigma, absolute_sigma=True, maxfev=10000)
        mu1, k1, w1, mu2, k2 = popt
        return {
            "success": True,
            "message": "ok",
            "mu": mu1,
            "sigma": nbd_std(mu1, k1),
            "skewness": nbd_skewness(mu1, k1),
            "params": popt,
        }
    except (RuntimeError, ValueError) as e:
        # Fallback: single-NBD fit on peak region
        return _fit_single_nbd_fallback(x, y_norm, sigma, str(e))


def _failed_nbd_result(message: str) -> dict:
    return {"success": False, "message": message,
            "mu": np.nan, "sigma": np.nan, "skewness": np.nan,
            "params": np.full(5, np.nan)}


def _fit_single_nbd_fallback(x, y_norm, sigma, orig_err: str) -> dict:
    """Single-NBD fit as fallback when two-NBD fails."""
    def single_nbd(x, mu, k):
        return nbd_pmf(x, mu, k)

    try:
        peak_x = x[np.argmax(y_norm)]
        popt, _ = curve_fit(single_nbd, x, y_norm,
                            p0=[peak_x, 2.0],
                            bounds=([0.1, 0.1], [1e4, 50.]),
                            sigma=sigma, absolute_sigma=True, maxfev=5000)
        mu, k = popt
        return {
            "success": True,
            "message": f"single-NBD fallback (two-NBD failed: {orig_err})",
            "mu": mu,
            "sigma": nbd_std(mu, k),
            "skewness": nbd_skewness(mu, k),
            "params": np.array([mu, k, 1.0, mu * 1.5, 0.5]),
        }
    except Exception as e2:
        return _failed_nbd_result(f"both fits failed: {orig_err}; {e2}")


# ---------------------------------------------------------------------------
# NBD sampling for Glauber model
# ---------------------------------------------------------------------------

def sample_nbd_refmult(
    npart: np.ndarray,
    ncoll: np.ndarray,
    npp: float,
    k: float,
    x: float,
    eff: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample simulated RefMult for each Glauber event.

    Model (PhysRevC.105.014901, eq. 6-7):
      N_i   = (1-x) * Npart_i/2 + x * Ncoll_i   [number of NN sources]
      mu_i  = npp * N_i
      n_i   ~ sum of N_i iid NBD(npp, k)  =  NBD(N_i*npp, N_i*k)
      p_det(n) = 0.98 * (1 - n * eff / 540.0)
      RefMult_i ~ Binomial(n_i, p_det(n_i))

    Parameters
    ----------
    npart, ncoll : Glauber arrays
    npp  : mean multiplicity per NN collision
    k    : NBD dispersion per NN collision
    x    : hard/soft mixing fraction (x=0 → pure Npart/2, x=1 → pure Ncoll)
    eff  : efficiency slope (mEfficiency in STAR code)
    rng  : numpy random Generator

    Returns
    -------
    refmult_mc : int array of same length as npart
    """
    N  = (1.0 - x) * npart / 2.0 + x * ncoll   # number of NN sources per event
    mu = npp * N                           # total mean multiplicity
    mu = np.maximum(mu, 1e-6)

    # k scales with N: sum of N iid NBD(npp, k) = NBD(N*npp, N*k)
    k_eff = k * np.maximum(N, 1e-6)       # per-event effective k

    # Use Gamma-Poisson decomposition (handles non-integer, per-element k_eff):
    #   NBD(mu, k_eff) = Poisson(Gamma(k_eff, mu/k_eff))
    gamma_samp = rng.gamma(k_eff, mu / k_eff)
    n_raw = rng.poisson(gamma_samp).astype(np.int32)

    # Detection efficiency: p_det(n) = 0.98 * (1 - n * eff / 540.0)
    p_det = 0.98 * (1.0 - n_raw.astype(float) * eff / 540.0)
    p_det = np.clip(p_det, 0.0, 1.0)
    refmult = rng.binomial(n=n_raw, p=p_det)

    return refmult.astype(np.int32)
