"""D5: system-level design-space dataset for switched thermometry (synthetic inputs, analytical outputs).

Each row is one candidate measurement system: a topology, a sensor count, a number of shared
detectors and rings per port, plus the physical parameters the brief asks to vary (waveguide
routing length, propagation, coupling and switch losses, element crosstalk, laser power,
detector noise, sweep speed, frame time, ring Q, temperature span and tolerances). Inputs are
drawn by Latin-hypercube sampling from the ranges in PARAMS (each range is justified there);
outputs are computed with the closed-form rules M1-M4 / R1-R5, which were themselves checked
against the field-level Monte Carlo (D2).

Provenance labels used in the manifest:
  literature  - value or range taken from a cited publication
  analytical  - computed by our closed-form model
  synthetic   - sampled by us (design choice / assumption), not measured
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .architecture import LinkParams, element_count, insertion_loss_db, stages
from .measurement_model import C_INC_LS, crb_sigma_lambda, relative_noise_density, wdm_channels

# name: (low, high, scale, provenance, justification)
PARAMS = {
    "log2_N":          (3, 10, "int", "synthetic", "8-1024 sensors: thesis target is 'many sensors'"),
    "il_sw_db":        (0.05, 1.0, "lin", "literature",
                        "per-element excess loss; TriPleX stress-optic actuator <0.01 dB [Roeloffzen 2018]; "
                        "SiN TO MZI 0.3-0.4 dB reported; 1 dB as a pessimistic bound"),
    "eps_db":          (-60, -15, "lin", "literature",
                        "element leakage: MZI fabrics -20 to -40 dB [Tanizawa 2015, Bao 2025]; MEMS >60 dB [Seok 2016]"),
    "prop_db_cm":      (0.01, 1.0, "log", "literature", "TriPleX ADS <=0.1 dB/cm [Roeloffzen 2018]; 1 dB/cm for unoptimised SiN"),
    "route_cm_stage":  (0.05, 1.0, "log", "synthetic", "routing length per tree stage (layout choice)"),
    "coupling_db":     (0.5, 11.0, "lin", "analytical",
                        "per facet; 1.3 dB (lensed fibre) and 10.6 dB (SMF-28) from our mode-overlap calculation"),
    "p_laser_dbm":     (-10, 13, "lin", "synthetic", "on-chip laser power range of tunable lasers (assumption)"),
    "nep_w":           (1e-14, 1e-11, "log", "synthetic", "photoreceiver noise-equivalent power (assumption)"),
    "rin_db_hz":       (-160, -135, "lin", "synthetic", "laser relative intensity noise (assumption)"),
    "frame_s":         (0.01, 10.0, "log", "synthetic", "time to read every sensor once (application)"),
    "sweep_nm_s":      (10, 1000, "log", "synthetic", "laser sweep speed (assumption)"),
    "q_loaded":        (3e4, 1e6, "log", "synthetic", "ring loaded Q; Q_i = 3.2e6 at 0.1 dB/cm (analytical)"),
    "dT_range":        (10, 100, "lin", "synthetic", "operating temperature span (application)"),
    "dT_tol_mK":       (1, 1000, "log", "synthetic", "bias and noise tolerance (application)"),
}
TOPOLOGIES = ("star", "os", "is", "ds", "xbar")
S_UM_K = 14.19e-6      # analytical: our mode solver, TriPleX ADS, 1550 nm
FSR_UM = 2.118e-3      # analytical: R = 100 um ring (ADS minimum bend radius, literature)
LAM_UM = 1.55
C_PEAK = 0.9685        # analytical: drop-port peak field transmission at Q_L = 1e5 (weak Q dependence)
P95_FACTOR = 0.30      # synthetic-derived: 95th-percentile error / first-order bound, from D2


def _sample(n, seed):
    keys = list(PARAMS)
    U = qmc.LatinHypercube(d=len(keys) + 3, seed=seed).random(n)
    out = {}
    for j, k in enumerate(keys):
        lo, hi, sc, *_ = PARAMS[k]
        u = U[:, j]
        if sc == "int":
            out[k] = np.floor(lo + u * (hi - lo + 1)).astype(int)
        elif sc == "log":
            out[k] = 10 ** (np.log10(lo) + u * (np.log10(hi) - np.log10(lo)))
        else:
            out[k] = lo + u * (hi - lo)
    out["topology"] = np.array(TOPOLOGIES)[np.floor(U[:, -3] * len(TOPOLOGIES)).astype(int)]
    out["log2_D_frac"] = U[:, -2]      # D = 2^floor(frac * log2 N)
    out["K"] = 1 + np.floor(U[:, -1] * 4).astype(int)
    return pd.DataFrame(out)


def evaluate_row(r):
    N = 2 ** int(r.log2_N)
    D = 2 ** int(math.floor(r.log2_D_frac * (int(r.log2_N) - 1)))   # at least 2 sensors per detector
    K = int(r.K)
    topo = r.topology
    P = math.ceil(N / K)
    n = max(1, math.ceil(P / D))
    lp = LinkParams(il_sw_db=r.il_sw_db, eps_sw=10 ** (r.eps_db / 10), prop_db_cm=r.prop_db_cm,
                    route_cm_per_stage=r.route_cm_stage, coupling_db=r.coupling_db)
    il = insertion_loss_db(topo, N, D, K, lp)
    gamma = LAM_UM / r.q_loaded
    p_rx = 1e-3 * 10 ** (r.p_laser_dbm / 10) * 10 ** (-il / 10) * C_PEAK ** 2
    sig_rel = relative_noise_density(p_rx, 1.0, r.nep_w, r.rin_db_hz)
    W = K * S_UM_K * r.dT_range + 10 * gamma
    tau = r.frame_s / n
    sigma_T = crb_sigma_lambda(W, gamma, 1.0, sig_rel, tau) / S_UM_K
    eps = lp.eps_sw
    s = stages(n)
    if topo == "star" or s == 0:
        A = 0.0
    elif topo in ("os", "is"):
        A = s * math.sqrt(eps)
    elif topo == "ds":
        A = s * eps
    else:  # crossbar: up to n-1 off elements in a path
        A = (n - 1) * math.sqrt(eps)
    bias_bound = A * gamma / (2 * C_PEAK) / S_UM_K
    tol = r.dT_tol_mK * 1e-3
    k_max = wdm_channels(FSR_UM, S_UM_K, r.dT_range, gamma, tol)
    wdm_ok = (n * K <= k_max) if topo == "star" else (K <= k_max)
    sweep_ok = tau >= W / (r.sweep_nm_s * 1e-3)
    noise_ok = sigma_T <= tol
    bias_ok = P95_FACTOR * bias_bound <= tol
    return dict(N=N, D=D, K=K, ports=P, n_per_detector=n, stages=s,
                elements=element_count(topo, N, D, K), il_db=il, p_rx_w=p_rx, sigma_rel=sig_rel,
                sigma_T_K=sigma_T, bias_bound_K=bias_bound, bias_p95_K=P95_FACTOR * bias_bound,
                k_max=k_max, wdm_ok=wdm_ok, sweep_ok=sweep_ok, noise_ok=noise_ok, bias_ok=bias_ok,
                feasible=bool(wdm_ok and sweep_ok and noise_ok and bias_ok))


def generate(n_rows=20000, seed=42):
    X = _sample(n_rows, seed)
    Y = pd.DataFrame([evaluate_row(r) for r in X.itertuples(index=False)])
    return pd.concat([X.drop(columns=["log2_N", "log2_D_frac", "K"]), Y], axis=1)
