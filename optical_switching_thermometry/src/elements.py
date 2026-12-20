"""Building blocks: the Mach-Zehnder switch element and the ring-resonator thermometer.

MZI switch element
------------------
2x2 MZI = coupler(kappa1) -> phase(phi) on the upper arm -> coupler(kappa2).
Coupler transfer  C(k) = [[sqrt(1-k), i sqrt(k)], [i sqrt(k), sqrt(1-k)]].
With ideal 50:50 couplers the MZI switches completely; with power-splitting errors
dk1, dk2 the best achievable leakage of the two states is

    bar-state  leakage ~ (dk1 - dk2)^2      cross-state leakage ~ (dk1 + dk2)^2

(to second order), which is why bar and cross extinction differ when coupler errors are
correlated on a chip (Zhu et al., IEEE Photonics J. 2018). We always assume the phase is
calibrated to the optimum, so the residual leakage is set by the couplers alone.

Ring thermometer
----------------
All-pass ring, through-port field  t = (r - a e^{i theta}) / (1 - r a e^{i theta}),
theta = 2 pi n_eff(lam, T) L / lam (Bogaerts et al., Laser Photonics Rev. 2012).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def coupler(k):
    s, c = np.sqrt(k), np.sqrt(1 - k)
    return np.array([[c, 1j * s], [1j * s, c]])


def mzi(k1, k2, phi, il_db=0.0):
    """Field transfer matrix of a 2x2 MZI with excess loss il_db (applied to both arms)."""
    a = 10 ** (-il_db / 20)
    P = np.diag([np.exp(1j * phi), 1.0])
    return a * coupler(k2) @ P @ coupler(k1)


def best_phase(k1, k2, out_port, in_port):
    """Phase that maximises |M[out, in]| (the calibrated operating point)."""
    phis = np.linspace(0, 2 * np.pi, 721)
    vals = [abs(mzi(k1, k2, p)[out_port, in_port]) for p in phis]
    p0 = phis[int(np.argmax(vals))]
    # refine
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda p: -abs(mzi(k1, k2, p)[out_port, in_port]), bracket=(p0 - 0.02, p0, p0 + 0.02))
    return float(r.x)


def leakage_from_couplers(dk1, dk2):
    """Calibrated leakage (power) of an MZI routing input 0 -> output 0 (bar) and input 0 -> output 1 (cross).

    Returns (eps_bar, eps_cross): power left in the unwanted output after the phase is optimised.
    """
    k1, k2 = 0.5 + dk1, 0.5 + dk2
    out = []
    for target in (0, 1):
        p = best_phase(k1, k2, target, 0)
        M = mzi(k1, k2, p)
        out.append(abs(M[1 - target, 0]) ** 2 / (abs(M[0, 0]) ** 2 + abs(M[1, 0]) ** 2))
    return tuple(out)


def leakage_closed_form(dk1, dk2):
    """Exact closed form of the calibrated leakage for the two states.

    eps_bar   = (sqrt(k1 (1-k2)) - sqrt(k2 (1-k1)))^2     (bar state: in 0 -> out 0, phi = pi)
    eps_cross = (sqrt(k1 k2)     - sqrt((1-k1)(1-k2)))^2  (cross state: in 0 -> out 1, phi = 0)
    """
    k1, k2 = 0.5 + np.asarray(dk1), 0.5 + np.asarray(dk2)
    eb = (np.sqrt(k1 * (1 - k2)) - np.sqrt(k2 * (1 - k1))) ** 2
    ec = (np.sqrt(k1 * k2) - np.sqrt((1 - k1) * (1 - k2))) ** 2
    return eb, ec


@dataclass
class Ring:
    """All-pass ring thermometer on the TriPleX ADS waveguide.

    Defaults: radius 100 um (paper's minimum bend radius for ADS), propagation loss 0.1 dB/cm
    (paper's upper bound), n_eff, n_g and dn_eff/dT from our mode solver (src/waveguide.py).
    `r` sets the loaded Q; over-coupling (r < a) widens the dip.
    """
    radius_um: float = 100.0
    loss_db_cm: float = 0.1
    neff: float = 1.5369
    ng: float = 1.8054
    dneff_dT: float = 1.653e-5
    lam0_um: float = 1.55
    r: float | None = None      # self-coupling; None -> chosen for target loaded Q
    q_loaded: float = 1.0e5
    lam_offset_um: float = 0.0  # fabrication offset of the resonance
    port: str = "through"       # 'through' (all-pass dip) or 'drop' (symmetric add-drop peak)

    def __post_init__(self):
        self.L = 2 * np.pi * self.radius_um
        self.a = 10 ** (-self.loss_db_cm * 1e-4 * self.L / 20)
        if self.r is None:
            # loaded FWHM in round-trip phase: d_theta = 2(1 - x)/sqrt(x) = 2 pi ng L / (lam Q),
            # x = r a (all-pass) or r^2 a (symmetric add-drop)
            h = np.pi * self.ng * self.L / (self.lam0_um * self.q_loaded)  # = d_theta / 2
            s = (-h + np.sqrt(h ** 2 + 4)) / 2  # s = sqrt(x) solves (1 - s^2)/s = h
            x = s ** 2
            r = x / self.a if self.port == "through" else np.sqrt(x / self.a)
            self.r = min(r, 0.999999)

    @property
    def _x(self):
        return self.r * self.a if self.port == "through" else self.r ** 2 * self.a

    @property
    def q_intrinsic(self):
        alpha = self.loss_db_cm * 100 / 4.343  # 1/m
        return 2 * np.pi * self.ng / (self.lam0_um * 1e-6 * alpha)

    @property
    def fsr_um(self):
        return self.lam0_um ** 2 / (self.ng * self.L)

    @property
    def fwhm_um(self):
        x = self._x
        return (1 - x) / (np.pi * np.sqrt(x)) * self.fsr_um

    @property
    def sensitivity_um_per_K(self):
        return self.lam0_um / self.ng * self.dneff_dT

    def through(self, lam_um, T, T0=295.0):
        """Complex through-port field transmission at wavelength lam_um and temperature T."""
        dlam = lam_um - self.lam0_um
        # phase referenced so that a resonance sits at lam0 + lam_offset at T0
        theta = 2 * np.pi * self.ng * self.L * (-(dlam - self.lam_offset_um)) / self.lam0_um ** 2 \
            + 2 * np.pi * self.L * self.dneff_dT * (T - T0) / self.lam0_um
        e = np.exp(1j * theta)
        if self.port == "through":
            return (self.r - self.a * e) / (1 - self.r * self.a * e)
        # symmetric add-drop, drop port (Bogaerts 2012, Eq. for the drop field)
        return -(1 - self.r ** 2) * np.sqrt(self.a) * np.exp(1j * theta / 2) / (1 - self.r ** 2 * self.a * e)

    def field(self, lam_um, T, T0=295.0):
        return self.through(lam_um, T, T0)

    def resonance_um(self, T, T0=295.0):
        return self.lam0_um + self.lam_offset_um + self.sensitivity_um_per_K * (T - T0)
