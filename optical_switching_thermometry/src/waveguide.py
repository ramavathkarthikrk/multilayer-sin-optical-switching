"""Finite-difference mode solver for the TriPleX asymmetric double-stripe (ADS) waveguide.

Method
------
Semi-vectorial finite differences for the quasi-TE (Ex-dominant) mode. The operator

    d/dx[ (1/n^2) d(n^2 Ex)/dx ] + d^2 Ex/dy^2 + k0^2 n^2 Ex = beta^2 Ex

keeps the correct jump of Ex across the vertical sidewalls, while Ex is continuous across
the horizontal Si3N4/SiO2 interfaces (it is tangential there). Because the ADS stripes are
thin and wide, the horizontal interfaces dominate and this approximation is good; it is
validated against the published values of Roeloffzen et al., IEEE JSTQE 24, 4400321 (2018),
doi:10.1109/JSTQE.2018.2793945 (Table II: n_eff = 1.535, n_g = 1.77, MFD 1.5 x 1.2 um).

Geometry (paper Fig. 2 / thesis slide 4): bottom stripe t_g1, intermediate SiO2 t_int, top
stripe t_g2, width w measured at the top of the top stripe, sidewall angle alpha for the
whole etched stack (one etch). Cladding is SiO2 all around.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .materials import n_sin, n_sio2, T_REF


@dataclass(frozen=True)
class ADSGeometry:
    t_g1: float = 0.075   # um, bottom Si3N4 stripe
    t_int: float = 0.100  # um, intermediate SiO2 (TEOS)
    t_g2: float = 0.175   # um, top Si3N4 stripe
    w: float = 1.1        # um, top width
    alpha_deg: float = 82.0  # sidewall angle

    @property
    def height(self):
        return self.t_g1 + self.t_int + self.t_g2


@dataclass(frozen=True)
class Grid:
    dx: float = 0.025   # um
    dy: float = 0.0125  # um
    half_w: float = 3.0  # um, computational half-width in x
    below: float = 2.0   # um of cladding below the stack
    above: float = 2.0   # um of cladding above the stack


def index_map(geo: ADSGeometry, lam, T=T_REF, grid: Grid = Grid(), sub=8):
    """Return x, y (cell centres) and n^2 on the grid, with sub-pixel averaging of n^2."""
    nx = int(round(2 * grid.half_w / grid.dx))
    ny = int(round((grid.below + geo.height + grid.above) / grid.dy))
    x = (np.arange(nx) + 0.5) * grid.dx - grid.half_w
    y = (np.arange(ny) + 0.5) * grid.dy - grid.below  # y = 0 at the bottom of the stack
    eps_c, eps_n = n_sio2(lam, T) ** 2, n_sin(lam, T) ** 2
    cot = 1.0 / np.tan(np.radians(geo.alpha_deg))
    layers = [(0.0, geo.t_g1), (geo.t_g1 + geo.t_int, geo.height)]  # Si3N4 slabs
    # sub-sample each cell to get the Si3N4 fill fraction
    s = (np.arange(sub) + 0.5) / sub - 0.5
    xs = (x[:, None] + s[None, :] * grid.dx)            # nx, sub
    ys = (y[:, None] + s[None, :] * grid.dy)            # ny, sub
    fill = np.zeros((nx, ny))
    for (y0, y1) in layers:
        in_layer = (ys >= y0) & (ys < y1)                # ny, sub
        if not in_layer.any():
            continue
        half_width = 0.5 * geo.w + (geo.height - ys) * cot  # ny, sub  (wider at the bottom)
        inside = (np.abs(xs[:, None, :, None]) <= half_width[None, :, None, :]) & in_layer[None, :, None, :]
        fill += inside.mean(axis=(2, 3))
    eps = eps_c + (eps_n - eps_c) * np.clip(fill, 0, 1)
    return x, y, eps


def _operator(eps, k0, dx, dy):
    nx, ny = eps.shape
    N = nx * ny
    idx = np.arange(N).reshape(nx, ny)
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r.ravel()); cols.append(c.ravel()); vals.append(v.ravel())

    # x-part with the semi-vectorial Ex interface condition
    e = eps
    ep = np.empty_like(e); ep[:-1] = e[1:]; ep[-1] = e[-1]
    em = np.empty_like(e); em[1:] = e[:-1]; em[0] = e[0]
    cp = 2 * ep / (e + ep) / dx ** 2
    cm = 2 * em / (e + em) / dx ** 2
    c0 = -(2 * e / (e + ep) + 2 * e / (e + em)) / dx ** 2
    # y-part (Ex continuous across horizontal interfaces)
    c0 = c0 - 2 / dy ** 2 + k0 ** 2 * e
    add(idx, idx, c0)
    add(idx[:-1], idx[1:], cp[:-1]); add(idx[1:], idx[:-1], cm[1:])
    add(idx[:, :-1], idx[:, 1:], np.full((nx, ny - 1), 1 / dy ** 2))
    add(idx[:, 1:], idx[:, :-1], np.full((nx, ny - 1), 1 / dy ** 2))
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    return A  # Dirichlet (Ex = 0) at the window edges


@dataclass
class Mode:
    neff: float
    field: np.ndarray  # Ex on the grid, normalised to max |Ex| = 1
    x: np.ndarray
    y: np.ndarray


def solve_te0(geo: ADSGeometry, lam=1.55, T=T_REF, grid: Grid = Grid()) -> Mode:
    x, y, eps = index_map(geo, lam, T, grid)
    k0 = 2 * np.pi / lam
    A = _operator(eps, k0, grid.dx, grid.dy)
    sigma = (k0 * np.sqrt(eps.max())) ** 2
    vals, vecs = spla.eigs(A, k=1, sigma=sigma, which="LM")
    beta2 = vals[0].real
    f = np.abs(vecs[:, 0].real).reshape(eps.shape)
    f /= f.max()
    return Mode(np.sqrt(beta2) / k0, f, x, y)


def mfd_1e2(mode: Mode):
    """1/e^2 mode-field diameters (x, y) of the intensity |Ex|^2, in um."""
    I = mode.field ** 2
    out = []
    for axis, coord in ((1, mode.x), (0, mode.y)):
        prof = I.max(axis=axis)
        above = coord[prof >= np.exp(-2) * prof.max()]
        out.append(above.max() - above.min())
    return tuple(out)


def confinement_sin(geo: ADSGeometry, mode: Mode, lam=1.55, grid: Grid = Grid()):
    """Fraction of |Ex|^2 inside Si3N4 (a scalar estimate of the core confinement)."""
    _, _, eps = index_map(geo, lam, T_REF, grid)
    ec, en = n_sio2(lam) ** 2, n_sin(lam) ** 2
    fill = (eps - ec) / (en - ec)
    I = mode.field ** 2
    return float((I * fill).sum() / I.sum())


def characterise(geo: ADSGeometry = ADSGeometry(), lam=1.55, T=T_REF, grid: Grid = Grid(),
                 dlam=0.01, dT=10.0):
    """n_eff, group index, dn_eff/dT, ring resonance shift dlambda/dT, MFD and confinement.

    n_g = n_eff - lam * dn_eff/dlam (central difference, +-dlam).
    dn_eff/dT from a +-dT central difference using the material thermo-optic coefficients.
    dlambda_res/dT = (lam / n_g) * dn_eff/dT  (thermo-optic only; thermal expansion of the
    silicon substrate adds ~ lam * 2.6e-6/K * n_eff/n_g and is reported separately).
    """
    m0 = solve_te0(geo, lam, T, grid)
    mp = solve_te0(geo, lam + dlam, T, grid).neff
    mm = solve_te0(geo, lam - dlam, T, grid).neff
    ng = m0.neff - lam * (mp - mm) / (2 * dlam)
    tp = solve_te0(geo, lam, T + dT, grid).neff
    tm = solve_te0(geo, lam, T - dT, grid).neff
    dndT = (tp - tm) / (2 * dT)
    mfdx, mfdy = mfd_1e2(m0)
    return dict(neff=m0.neff, ng=ng, dneff_dT=dndT,
                dlam_dT_pm_per_K=lam / ng * dndT * 1e6,
                mfd_x_um=mfdx, mfd_y_um=mfdy,
                gamma_sin=confinement_sin(geo, m0, lam, grid), mode=m0)


def fiber_coupling_db(mode: Mode, mfd_fiber_um: float):
    """Butt-coupling loss (dB, one facet, no Fresnel/misalignment) between the computed mode
    and a Gaussian fibre mode of 1/e^2 intensity diameter mfd_fiber_um, from the overlap
    integral |<E_wg|E_f>|^2 / (<E_wg|E_wg><E_f|E_f>)."""
    X, Y = np.meshgrid(mode.x, mode.y, indexing="ij")
    yc = (mode.y * (mode.field ** 2).sum(0)).sum() / (mode.field ** 2).sum()
    w = mfd_fiber_um / 2
    Ef = np.exp(-(X ** 2 + (Y - yc) ** 2) / w ** 2)
    dA = (mode.x[1] - mode.x[0]) * (mode.y[1] - mode.y[0])
    # the guided mode is negligible outside the window; the fibre norm is taken analytically
    # (integral of exp(-2 r^2/w^2) over the plane = pi w^2 / 2) so a wide fibre mode is not truncated
    eta = ((mode.field * Ef).sum() * dA) ** 2 / ((mode.field ** 2).sum() * dA * np.pi * w ** 2 / 2)
    return float(-10 * np.log10(eta))


def perturbed(geo: ADSGeometry, **kw) -> ADSGeometry:
    return replace(geo, **kw)


# Fabrication-variation ranges for the sweep (my choice, stated in the dataset report):
# +-10 % on each film thickness (LPCVD run-to-run and across-wafer), +-100 nm on width
# (lithography CD), 78-86 deg sidewall (etch). Centre values = Roeloffzen 2018 / thesis slide 4.
SWEEP_RANGES = dict(t_g1=(0.0675, 0.0825), t_int=(0.090, 0.110), t_g2=(0.1575, 0.1925),
                    w=(1.0, 1.2), alpha_deg=(78.0, 86.0))


def geometry_sweep(n_samples=300, seed=0, lam=1.55, grid: Grid = Grid(), checkpoint=None, every=10):
    """Latin-hypercube sweep of the ADS geometry; returns a list of dicts (one per sample).
    If `checkpoint` is a path, partial results are written there every `every` samples."""
    from scipy.stats import qmc
    keys = list(SWEEP_RANGES)
    lo = np.array([SWEEP_RANGES[k][0] for k in keys]); hi = np.array([SWEEP_RANGES[k][1] for k in keys])
    U = qmc.LatinHypercube(d=len(keys), seed=seed).random(n_samples)
    rows = []
    for i, u in enumerate(U):
        p = dict(zip(keys, lo + u * (hi - lo)))
        r = characterise(ADSGeometry(**p), lam=lam, grid=grid)
        r.pop("mode")
        rows.append({"sample": i, **p, **{k: float(v) for k, v in r.items()}})
        if checkpoint and (i + 1) % every == 0:
            import pandas as pd
            pd.DataFrame(rows).to_csv(checkpoint, index=False)
            print(f"waveguide sweep: {i + 1}/{n_samples}", flush=True)
    return rows
