"""Field-level Monte Carlo of N ring thermometers read through MZI switch trees.

What is simulated
-----------------
* n ports (one ring per port, K = 1) served by one detector through a binary tree of
  2x2 MZIs with random coupler errors (dk ~ N(0, sigma_k), chip-correlated with rho) and
  a per-element excess loss.
* Architectures: 'os' (broadcast + output tree), 'is' (input tree + passive combiner),
  'ds' (input tree + output tree, synchronised).
* Every path from laser to detector gets a random static phase (unequal path lengths).
* Light is coherent (one narrow-linewidth laser) or incoherent (powers add), selectable.
* The detector trace is fitted with a Lorentzian; the routing-induced temperature error is
  the change of the fitted resonance between a calibration (all sensors at T0) and an
  operating state (sensors at random temperatures in [T0, T0 + dT_range]).

Everything here is synthetic: it tests the analytic rules in measurement_model.py, it is not
a substitute for measured switch data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .elements import Ring


# ------------------------------------------------------------------ MZI coefficients
def _sc(dk1, dk2):
    k1, k2 = 0.5 + dk1, 0.5 + dk2
    return np.sqrt(k1), np.sqrt(1 - k1), np.sqrt(k2), np.sqrt(1 - k2)


def combiner_coeffs(dk1, dk2, sel, a=1.0):
    """2x1 element (output tree): field coefficients from (input0, input1) to output 0,
    with the phase calibrated to pass input `sel`. Derived from M = C(k2) P(phi) C(k1)."""
    s1, c1, s2, c2 = _sc(dk1, dk2)
    if sel == 0:   # phi = pi
        return a * np.array([-(c1 * c2 + s1 * s2), 1j * (s2 * c1 - s1 * c2)])
    return a * np.array([c1 * c2 - s1 * s2, 1j * (s1 * c2 + s2 * c1)])  # phi = 0


def splitter_coeffs(dk1, dk2, sel, a=1.0):
    """1x2 element (input tree): coefficients from input 0 to (output0, output1)."""
    s1, c1, s2, c2 = _sc(dk1, dk2)
    if sel == 0:
        return a * np.array([-(c1 * c2 + s1 * s2), 1j * (c2 * s1 - s2 * c1)])
    return a * np.array([c1 * c2 - s1 * s2, 1j * (s2 * c1 + c2 * s1)])


def tree_amplitudes(dk, sel_leaf, a, kind):
    """Field amplitude from each leaf to the root (kind='out') or root to each leaf ('in').

    dk : array (s, n/2, 2) of coupler errors per stage (stage 0 = next to the leaves).
    Elements on the selected path are set to pass it; off-path elements are parked in the
    'pass input/output 0' state.
    """
    s = dk.shape[0]
    n = 2 ** s
    amp = np.ones(n, dtype=complex)
    leaves = np.arange(n)
    for st in range(s):
        group = leaves >> (st + 1)           # element index at this stage
        side = (leaves >> st) & 1            # which input/output of that element
        sel_elem = sel_leaf >> (st + 1)
        sel_side = (sel_leaf >> st) & 1
        for e in np.unique(group):
            sel = sel_side if e == sel_elem else 0
            f = combiner_coeffs if kind == "out" else splitter_coeffs
            co = f(dk[st, e, 0], dk[st, e, 1], sel, a)
            m = group == e
            amp[m] *= co[side[m]]
    return amp


# ------------------------------------------------------------------ chip realisation
@dataclass
class Chip:
    s: int
    arch: str
    sigma_k: float = 0.02
    rho: float = 0.5
    il_db: float = 0.3
    seed: int = 0
    ring_kw: dict = field(default_factory=dict)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        n = 2 ** self.s
        shape = (max(self.s, 1), max(n // 2, 1), 2)

        def draw():
            g = rng.normal(0, self.sigma_k)          # chip-wide (correlated) part
            loc = rng.normal(0, self.sigma_k, shape)
            return np.sqrt(self.rho) * g + np.sqrt(1 - self.rho) * loc

        self.dk_in, self.dk_out = draw(), draw()
        self.a = 10 ** (-self.il_db / 20)
        self.phase = np.exp(1j * rng.uniform(0, 2 * np.pi, (n, 2)))  # static path phases
        proto = Ring(**self.ring_kw)
        offs = rng.uniform(-0.5, 0.5, n) * proto.fsr_um        # fabrication offsets
        self.rings = [Ring(**{**self.ring_kw, "lam_offset_um": o}) for o in offs]
        self.n = n

    def detector_field_terms(self, sel, lam, temps, coherent=True):
        """Return detector power vs wavelength when sensor `sel` is selected."""
        n = self.n
        if self.arch in ("is", "ds"):
            g = tree_amplitudes(self.dk_in, sel, self.a, "in") if self.s else np.ones(1)
        else:
            g = np.full(n, 1 / np.sqrt(n))
        if self.arch in ("os", "ds"):
            h = tree_amplitudes(self.dk_out, sel, self.a, "out") if self.s else np.ones(1)
        else:
            h = np.full(n, 1 / np.sqrt(n))
        coef = g * h * self.phase[:, 0] * self.phase[:, 1]
        t = np.array([r.through(lam, T) for r, T in zip(self.rings, temps)])  # n x M
        if coherent:
            return np.abs((coef[:, None] * t).sum(0)) ** 2
        return (np.abs(coef[:, None]) ** 2 * np.abs(t) ** 2).sum(0)


# ------------------------------------------------------------------ estimator
def lorentz(p, x):
    B, A, x0, G = p
    return B + A / (1 + (2 * (x - x0) / G) ** 2)


def fit_resonance(lam, P, gamma_guess, port="through"):
    """Least-squares Lorentzian fit (offset, amplitude, centre, width) within +-5 FWHM of the
    extremum; returns the fitted centre. A dip has A < 0, a drop-port peak A > 0."""
    # locate the extremum on a lightly smoothed trace (box of ~FWHM/2) so noise spikes don't win
    step = lam[1] - lam[0]
    k = max(1, int(round(0.5 * gamma_guess / step)))
    Ps = np.convolve(np.pad(P, k, mode="edge"), np.ones(k) / k, mode="same")[k:-k]
    i0 = int(np.argmin(Ps) if port == "through" else np.argmax(Ps))
    m = np.abs(lam - lam[i0]) < 5 * gamma_guess
    x, y = lam[m], P[m]
    base = np.percentile(P, 95) if port == "through" else np.percentile(P, 5)
    p0 = [base, y[np.argmin(np.abs(x - lam[i0]))] - base, lam[i0], gamma_guess]
    scale = max(abs(p0[1]), 1e-12)
    r = least_squares(lambda p: lorentz(p, x) - y, p0, x_scale=[scale, scale, gamma_guess, gamma_guess])
    return r.x[2]


def two_sensor_worst_bias(X, coherent, port="drop", q_loaded=1e5, n_off=61, n_phase=24):
    """Worst-case resonance shift (um) of a selected ring when ONE identical neighbour leaks
    with power fraction X, scanned over the neighbour's detuning (+-3 FWHM) and, if coherent,
    over the relative phase. Used to test rules (M2)-(M4)."""
    r0 = Ring(q_loaded=q_loaded, port=port)
    G = r0.fwhm_um
    lam = np.linspace(r0.lam0_um - 6 * G, r0.lam0_um + 6 * G, 1201)
    t0 = r0.through(lam, 295.0)
    worst = 0.0
    phases = np.linspace(0, 2 * np.pi, n_phase, endpoint=False) if coherent else [0.0]
    for off in np.concatenate([np.linspace(-3 * G, 3 * G, n_off), [-20 * G, 20 * G]]):
        tj = Ring(q_loaded=q_loaded, port=port, lam_offset_um=off).through(lam, 295.0)
        for ph in phases:
            if coherent:
                P = np.abs(np.sqrt(1 - X) * t0 + np.sqrt(X) * np.exp(1j * ph) * tj) ** 2
            else:
                P = (1 - X) * np.abs(t0) ** 2 + X * np.abs(tj) ** 2
            worst = max(worst, abs(fit_resonance(lam, P, G, port) - r0.lam0_um))
    return worst, G


@dataclass
class SimConfig:
    arch: str = "ds"
    s: int = 3                 # stages -> n = 2**s ports on this detector
    sigma_k: float = 0.02      # coupler power-splitting error (std)
    rho: float = 0.5           # chip-wide correlation of coupler errors
    il_db: float = 0.3
    coherent: bool = True
    q_loaded: float = 1e5
    T0: float = 295.0
    dT_range: float = 50.0
    n_temp_draws: int = 3
    pts_per_fwhm: float = 8.0
    port: str = "drop"


def leak_amplitude(chip: "Chip", sel: int):
    """Leaked field amplitude A (sum over unselected paths, relative to the selected path)
    and incoherent leaked power X, from the chip's actual tree coefficients."""
    n = chip.n
    g = tree_amplitudes(chip.dk_in, sel, chip.a, "in") if chip.arch in ("is", "ds") and chip.s else np.full(n, 1 / np.sqrt(n))
    h = tree_amplitudes(chip.dk_out, sel, chip.a, "out") if chip.arch in ("os", "ds") and chip.s else np.full(n, 1 / np.sqrt(n))
    c = np.abs(g * h)
    others = np.delete(c, sel)
    return float(others.sum() / c[sel]), float((others ** 2).sum() / c[sel] ** 2)


def run_config(cfg: SimConfig, n_chips=10, seed0=0):
    """Per-sensor records for n_chips chips: worst routing error over the temperature draws,
    and the chip's own leak amplitude A and power X for that sensor."""
    recs = []
    for c in range(n_chips):
        seed = seed0 + c
        errs, _, info = routing_error(cfg, seed=seed)
        chip = Chip(cfg.s, cfg.arch, cfg.sigma_k, cfg.rho, cfg.il_db, seed,
                    {"q_loaded": cfg.q_loaded, "port": cfg.port})
        errs = np.abs(errs).reshape(chip.n, cfg.n_temp_draws).max(1)
        for i in range(chip.n):
            A, X = leak_amplitude(chip, i)
            recs.append(dict(chip=seed, sensor=i, err_K=float(errs[i]), A=A, X=X,
                             S_um_K=info["S"], gamma_um=float(info["gamma"])))
    return recs


def routing_error(cfg: SimConfig, seed=0, noise_sigma_rel=None, tau=None):
    """Noise-free routing-induced temperature errors (K) for every sensor of one chip
    and n_temp_draws random temperature patterns; optionally also noisy errors."""
    rng = np.random.default_rng(10_000 + seed)
    chip = Chip(cfg.s, cfg.arch, cfg.sigma_k, cfg.rho, cfg.il_db, seed,
                {"q_loaded": cfg.q_loaded, "port": cfg.port})
    r0 = chip.rings[0]
    S, G = r0.sensitivity_um_per_K, r0.fwhm_um
    W = S * cfg.dT_range + 10 * G
    M = int(np.ceil(W / (G / cfg.pts_per_fwhm)))
    errs, noisy = [], []
    for i in range(chip.n):
        lam_c = r0.lam0_um + chip.rings[i].lam_offset_um
        lam = np.linspace(lam_c - 5 * G, lam_c + S * cfg.dT_range + 5 * G, M)
        P_cal = chip.detector_field_terms(i, lam, [cfg.T0] * chip.n, cfg.coherent)
        cal = fit_resonance(lam, P_cal, G, cfg.port)
        for _ in range(cfg.n_temp_draws):
            temps = cfg.T0 + rng.uniform(0, cfg.dT_range, chip.n)
            P = chip.detector_field_terms(i, lam, temps, cfg.coherent)
            est = cfg.T0 + (fit_resonance(lam, P, G, cfg.port) - cal) / S
            errs.append(est - temps[i])
            if noise_sigma_rel is not None:
                # white noise of density sigma_rel relative to the resonance contrast
                contrast = P.max() - P.min()
                sig = noise_sigma_rel * np.sqrt(M / (2 * tau)) * contrast
                Pn = P + rng.normal(0, sig, M)
                noisy.append(cfg.T0 + (fit_resonance(lam, Pn, G, cfg.port) - cal) / S - temps[i])
    return np.array(errs), (np.array(noisy) if noisy else None), dict(S=S, gamma=G, W=W, M=M)
