"""How routing changes a temperature reading: noise, crosstalk bias and calibration drift.

All results below are derived in documentation/derivations.md and checked against the
field-level Monte Carlo in src/network_sim.py.

Resonance-encoded sensor (ring), linewidth Gamma (FWHM), sensitivity S = dlam/dT
---------------------------------------------------------------------------------
Noise (Cramer-Rao bound, Lorentzian dip of depth Dp, white relative noise density sigma_rel
[1/sqrt(Hz)], laser swept over a window W in a dwell time tau, W >> Gamma):

    sigma_lam = (sigma_rel / Dp) * sqrt(W * Gamma / (pi * tau))                  (M1)

Crosstalk bias, leaked power fraction X (incoherent) or leaked field amplitude A (coherent):

    incoherent, identical neighbouring dip, worst offset Gamma/(2 sqrt 3):
        |dlam| <= 0.1624 * X * Gamma                                             (M2)
    coherent, through port of an all-pass ring with intrinsic share g_i = Q_L / Q_i:
        |dlam| <= A * Gamma / (4 g_i)        (= A*Gamma/2 at critical coupling)  (M3)
    coherent, drop port with peak field transmission c:
        |dlam| <= A * Gamma / (2 c)                                              (M4)

Temperature error = dlam / S.

Intensity-encoded sensor, logarithmic sensitivity beta = dlnP/dT
-----------------------------------------------------------------
    path-loss drift dL (dB)           : |dT| = 0.2303 * dL / beta                (M5)
    incoherent crosstalk (power ratio rho = P_j/P_i) : |dT| = X rho / beta       (M6)
    coherent crosstalk                : |dT| = 2 A sqrt(rho) / beta              (M7)

Two-colour (ratio) pyrometer, Wien approximation
------------------------------------------------
    dlnR/dT = (c2 / T^2) * (1/lam1 - 1/lam2)                                     (M8)
    differential path-loss drift dL12 (dB): |dT| = 0.2303 dL12 / (dlnR/dT)        (M9)
"""
from __future__ import annotations

import numpy as np

Q_E = 1.602176634e-19
H = 6.62607015e-34
C = 2.99792458e8
KB = 1.380649e-23
C2_UM_K = H * C / KB * 1e6  # second radiation constant in um*K (= 14387.77)


# ---------------------------------------------------------------- detector noise
def relative_noise_density(p_rx_w, responsivity=1.0, nep_w=1e-12, rin_db_hz=-145.0):
    """sigma_rel = i_noise / i_signal per sqrt(Hz): thermal (NEP), shot and laser RIN."""
    i_sig = responsivity * p_rx_w
    i_th2 = (responsivity * nep_w) ** 2
    i_shot2 = 2 * Q_E * i_sig
    i_rin2 = 10 ** (rin_db_hz / 10) * i_sig ** 2
    return np.sqrt(i_th2 + i_shot2 + i_rin2) / i_sig


# ---------------------------------------------------------------- resonance sensor
def crb_sigma_lambda(W, gamma, depth, sigma_rel, tau):
    """(M1): Cramer-Rao bound on the resonance wavelength (same unit as W, gamma)."""
    return sigma_rel / depth * np.sqrt(W * gamma / (np.pi * tau))


def ls_incoherent_coeff(half_window=5.0, n=4001):
    """Worst-case first-order shift (in FWHM per unit X) of a least-squares Lorentzian fit over
    +-half_window FWHM when an identical Lorentzian of relative weight X is added at offset Delta:
        c = max_Delta |int g(x) L(x - Delta) dx| / int g(x)^2 dx,
    with L(x) = 1/(1+4x^2) and g = dL/dx0 (the centre derivative); x in units of FWHM.
    The even fit parameters (offset, amplitude, width) are orthogonal to the odd g on a
    symmetric window, so they do not enter at first order."""
    x = np.linspace(-half_window, half_window, n)
    L = lambda u: 1 / (1 + 4 * u ** 2)
    g = 8 * x / (1 + 4 * x ** 2) ** 2
    den = np.trapezoid(g * g, x)
    deltas = np.linspace(0, 3, 601)
    vals = [abs(np.trapezoid(g * L(x - d), x)) / den for d in deltas]
    i = int(np.argmax(vals))
    return vals[i], deltas[i]


C_INC_EXTREMUM = 0.1624              # local-extremum estimator, analytic (documentation/derivations.md)
C_INC_LS = ls_incoherent_coeff()[0]  # least-squares estimator used in this project


def bias_incoherent(X, gamma, estimator="ls"):
    """(M2) worst-case resonance shift for incoherent leakage X of an identical resonance."""
    return (C_INC_LS if estimator == "ls" else C_INC_EXTREMUM) * X * gamma


def bias_coherent_through(A, gamma, g_i=0.5):
    """(M3); g_i = Q_loaded / Q_intrinsic (0.5 at critical coupling)."""
    return A * gamma / (4 * g_i)


def bias_coherent_drop(A, gamma, c=1.0):
    """(M4)"""
    return A * gamma / (2 * c)


def wdm_guard_spacing(gamma, S, dT_tol):
    """Minimum spacing between neighbouring dips on one bus so the tail of one biases the
    other by less than dT_tol: from (M2) with X = 1 and the far-tail limit Delta >> Gamma,
    dlam ~ Gamma^4 / (16 Delta^3)  ->  Delta >= (Gamma^4 / (16 S dT_tol))^(1/3)."""
    return (gamma ** 4 / (16 * S * dT_tol)) ** (1 / 3)


def wdm_channels(fsr, S, dT_range, gamma, dT_tol, fab_spread=0.0):
    """Max sensors per bus: each channel needs S*dT_range of tuning room plus a guard."""
    per = S * dT_range + wdm_guard_spacing(gamma, S, dT_tol) + fab_spread
    return max(1, int(np.floor(fsr / per)))


# ---------------------------------------------------------------- pyrometry
def planck_single_mode_power(T, lam1_um, lam2_um, n_pol=1, n_pts=400):
    """Thermal power (W) carried by ONE spatial mode between lam1 and lam2 from a blackbody at T.
    Per mode and polarisation, the spectral power is h nu / (exp(h nu / kT) - 1) per Hz."""
    nu = np.linspace(C / (lam2_um * 1e-6), C / (lam1_um * 1e-6), n_pts)
    x = H * nu / (KB * T)
    spec = H * nu / np.expm1(x)
    return n_pol * np.trapezoid(spec, nu)


def two_colour_sensitivity(T, lam1_um, lam2_um):
    """(M8) dlnR/dT in 1/K."""
    return C2_UM_K / T ** 2 * (1 / lam1_um - 1 / lam2_um)


def two_colour_loss_bias(T, lam1_um, lam2_um, dL12_db):
    """(M9)"""
    return 0.2303 * dL12_db / two_colour_sensitivity(T, lam1_um, lam2_um)


def two_colour_crosstalk_bias(T_i, T_j, lam1_um, lam2_um, X, emissivity=1.0):
    """Exact bias of a two-colour reading of target i when a fraction X of target j's light
    leaks in (incoherent; thermal light). Uses narrow bands at lam1, lam2 (Planck law)."""
    def L(T, lam):
        return 1 / (lam ** 5 * np.expm1(C2_UM_K / (lam * T)))
    def T_from_ratio(R):
        # invert R = L(T,l1)/L(T,l2) by bisection on T
        lo, hi = 200.0, 5000.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if L(mid, lam1_um) / L(mid, lam2_um) < R:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    R = (L(T_i, lam1_um) + X * L(T_j, lam1_um)) / (L(T_i, lam2_um) + X * L(T_j, lam2_um))
    return T_from_ratio(R) - T_i


# ---------------------------------------------------------------- intensity sensor
def intensity_bias_loss(dL_db, beta):
    return 0.2303 * dL_db / beta


def intensity_bias_xt(X, rho, beta, coherent=False):
    return (2 * np.sqrt(X) * np.sqrt(rho) if coherent else X * rho) / beta
