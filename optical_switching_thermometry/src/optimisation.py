"""Architecture search: the fewest switch elements that keep a sensor network measurement-neutral.

A candidate (topology, K sensors per port, D detectors) is feasible for N sensors when
  (1) noise:  sigma_T <= sigma_T_max  within the frame time (rule R1, from M1),
  (2) bias :  worst-case crosstalk bias <= dT_bias_max      (rule R2, from M2-M4),
  (3) WDM  :  K <= K_max(FSR, S, dT_range, Gamma)            (rule R4),
and among the feasible candidates we minimise the number of detectors, then switch elements, then loss.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .architecture import LinkParams, element_count, insertion_loss_db, stages
from .measurement_model import (C_INC_LS, crb_sigma_lambda, relative_noise_density,
                                wdm_channels)


@dataclass
class SensorParams:
    S_um_K: float = 14.19e-6     # ring shift per kelvin (ADS, our mode solver)
    gamma_um: float = 15.5e-6    # loaded FWHM (Q_L = 1e5)
    fsr_um: float = 2.118e-3     # R = 100 um ring on ADS
    c_peak: float = 0.97         # drop-port peak field transmission
    dT_range: float = 50.0       # operating temperature span (K)


@dataclass
class Requirements:
    sigma_T_max: float = 0.01    # K, noise per reading
    dT_bias_max: float = 0.01    # K, non-calibratable routing bias
    frame_s: float = 1.0         # every sensor read once per frame


@dataclass
class SourceDetector:
    p_laser_w: float = 10e-3
    nep_w: float = 1e-12
    rin_db_hz: float = -145.0
    responsivity: float = 1.0
    sweep_um_s: float = 0.1      # laser sweep speed (100 nm/s); sets the minimum dwell per port


def crosstalk_bias_K(topo, n, eps, sp: SensorParams, coherent=True):
    """Worst-case bias (K) from switch leakage for drop-port ring read-out."""
    s = stages(n)
    if topo == "star" or s == 0:
        return 0.0
    if topo in ("os", "is"):
        A, X = s * math.sqrt(eps), s * eps
    elif topo == "ds":
        A, X = s * eps, s * eps ** 2
    elif topo == "xbar":
        A, X = (n - 1) * math.sqrt(eps), (n - 1) * eps
    else:  # spanke with parked ports
        A, X = 2 * s * eps, 2 * s * eps ** 2
    if coherent:
        return A * sp.gamma_um / (2 * sp.c_peak) / sp.S_um_K
    return C_INC_LS * X * sp.gamma_um / sp.S_um_K


def noise_K(topo, N, D, K, sp, sd, lp, req):
    P = math.ceil(N / K)
    n = math.ceil(P / D)
    il = insertion_loss_db(topo, N, D, K, lp)
    p_rx = sd.p_laser_w * 10 ** (-il / 10) * sp.c_peak ** 2
    sig_rel = relative_noise_density(p_rx, sd.responsivity, sd.nep_w, sd.rin_db_hz)
    W = K * (sp.S_um_K * sp.dT_range) + 10 * sp.gamma_um  # one sweep covers the K channels
    tau = req.frame_s / n
    sweep_ok = tau >= W / sd.sweep_um_s                    # rule R5: the sweep must fit the dwell
    return crb_sigma_lambda(W, sp.gamma_um, 1.0, sig_rel, tau) / sp.S_um_K, il, sweep_ok


def evaluate(N, topo, D, K, eps, sp=SensorParams(), sd=SourceDetector(), lp=LinkParams(),
             req=Requirements(), coherent=True):
    P = math.ceil(N / K)
    n = math.ceil(P / D)
    k_max = wdm_channels(sp.fsr_um, sp.S_um_K, sp.dT_range, sp.gamma_um, req.dT_bias_max)
    sig, il, sweep_ok = noise_K(topo, N, D, K, sp, sd, lp, req)
    if topo == "star":
        # passive: all n ports reach the detector together -> need n*K channels in one FSR
        k_ok = n * K <= k_max
    else:
        k_ok = K <= k_max
    bias = crosstalk_bias_K(topo, n, eps, sp, coherent)
    return dict(N=N, topo=topo, D=D, K=K, ports=P, n_per_det=n, stages=stages(n),
                elements=element_count(topo, N, D, K), il_db=il, sigma_T=sig, bias_T=bias,
                wdm_ok=k_ok, sweep_ok=sweep_ok,
                feasible=bool(k_ok and sweep_ok and sig <= req.sigma_T_max and bias <= req.dT_bias_max))


def search(N, eps=1e-3, topos=("star", "os", "is", "ds", "xbar"), D_list=(1, 2, 4, 8, 16),
           K_list=(1, 2, 3, 4, 6, 8), **kw):
    rows = [evaluate(N, t, D, K, eps, **kw) for t in topos for D in D_list for K in K_list
            if math.ceil(N / K) >= D]
    df = pd.DataFrame(rows)
    # objective: fewest shared detectors (the costly parts), then fewest switch elements, then loss
    return df.sort_values(["feasible", "D", "elements", "il_db"], ascending=[False, True, True, True])


def n_max(topo, eps=1e-3, D=1, K=1, n_cap=4096, **kw):
    """Largest N (power of two times K*D) that stays feasible."""
    best = 0
    N = K * D
    while N <= n_cap:
        if evaluate(N, topo, D, K, eps, **kw)["feasible"]:
            best = N
        N *= 2
    return best
