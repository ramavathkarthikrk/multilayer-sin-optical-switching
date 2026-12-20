"""Switching architectures for routing N sensors onto D shared detectors.

Notation
--------
N  number of sensors
K  sensors per switch port (wavelength-multiplexed rings in series on one bus; K = 1: no WDM)
P  = N / K  switch ports
D  number of shared detectors (each serves n = P / D ports, sequentially)
s  = ceil(log2 n) stages of a binary 1xn or nx1 MZI tree

Topologies (all deterministic: every sensor has one fixed, known path to its detector)
------------------------------------------------------------------------------------------
star  : passive 1:P splitter -> sensors -> passive n:1 combiner per detector (no switches;
        all n ports reach the detector together, so they must be told apart by wavelength).
os    : output-switched. Passive 1:P broadcast, then one nx1 MZI tree per detector.
is    : input-switched. Laser split 1:D, 1xn MZI tree per detector, passive n:1 combiner.
ds    : dual (synchronised) switching. Laser split 1:D, 1xn input tree and nx1 output tree
        per detector, set to the same sensor.
spanke: P x D Spanke network (P 1xD trees + D Px1 trees) after a passive 1:P broadcast;
        any detector can read any port (redundancy), unused ports parked on a dump port.
xbar  : P x D crossbar of 2x2 elements after a passive 1:P broadcast.

Loss of a passive single-mode 1:n split or n:1 combine is 10 log10(n) dB plus excess:
combining n mutually different (orthogonal-in-time, single-mode) inputs into one single-mode
output cannot be lossless (reciprocity / brightness theorem). Switches avoid this penalty.

Crosstalk (first-order, per path) is expressed through the per-element leakage eps:
os, is  : the unselected lit inputs leak through each of the s stages -> X ~ s * eps
ds      : light must leak through an input AND an output element of the same stage -> X ~ s * eps^2
          (incoherent sum) -- second order.
spanke  : ports parked on a dump port leak at second order -> X ~ (log2 D + log2 P) eps^2 ... (approx)
xbar    : up to P + D - 1 elements in a path; each off-element adds ~eps -> X ~ (P - 1) eps
"""
from __future__ import annotations

import math
from dataclasses import dataclass

TOPOLOGIES = ("star", "os", "is", "ds", "spanke", "xbar")


def stages(n: int) -> int:
    return 0 if n <= 1 else math.ceil(math.log2(n))


def db(x):
    return 10 * math.log10(x)


@dataclass
class LinkParams:
    il_sw_db: float = 0.3        # insertion loss per MZI element (dB) -- literature cases in data/raw
    eps_sw: float = 1e-3         # leakage per MZI element (linear), i.e. -30 dB
    split_excess_db: float = 0.1  # excess loss per passive 1x2 splitter/combiner stage
    prop_db_cm: float = 0.1      # waveguide propagation loss (TriPleX ADS upper bound)
    route_cm_per_stage: float = 0.2  # routing length per stage
    coupling_db: float = 2.6     # per facet (lensed fibre, from the mode-overlap estimate)
    n_facets: int = 2


def element_count(topo: str, N: int, D: int = 1, K: int = 1) -> int:
    P = math.ceil(N / K)
    n = math.ceil(P / D)
    if topo == "star":
        return 0
    if topo in ("os", "is"):
        return D * (n - 1)
    if topo == "ds":
        return 2 * D * (n - 1)
    if topo == "spanke":
        return P * (D - 1) + D * (P - 1) if D > 1 else (P - 1)
    if topo == "xbar":
        return P * D
    raise ValueError(topo)


def path_stats(topo: str, N: int, D: int = 1, K: int = 1):
    """Return (switch elements in the worst path, passive split/combine factor, passive stages)."""
    P = math.ceil(N / K)
    n = math.ceil(P / D)
    s = stages(n)
    if topo == "star":
        return 0, P * n, stages(P) + stages(n)          # split 1:P and combine n:1
    if topo == "os":
        return s, P, stages(P)                           # broadcast 1:P
    if topo == "is":
        return s, D * n, stages(D) + s                   # split 1:D and combine n:1
    if topo == "ds":
        return 2 * s, D, stages(D)
    if topo == "spanke":
        return stages(D) + stages(P), P, stages(P)
    if topo == "xbar":
        return P + D - 1, P, stages(P)
    raise ValueError(topo)


def insertion_loss_db(topo: str, N: int, D: int = 1, K: int = 1, p: LinkParams = LinkParams()):
    """Worst-path laser-to-detector loss (dB), excluding the sensor's own dip."""
    n_sw, passive_factor, passive_stages = path_stats(topo, N, D, K)
    route_stages = n_sw + passive_stages
    return (n_sw * p.il_sw_db + db(passive_factor) + passive_stages * p.split_excess_db
            + route_stages * p.route_cm_per_stage * p.prop_db_cm + p.n_facets * p.coupling_db)


def system_crosstalk(topo: str, N: int, D: int = 1, K: int = 1, eps: float = 1e-3):
    """First-order estimate of the leaked power fraction X reaching the detector.

    Returns (X_incoherent, A_coherent) where A_coherent is the worst-case coherent field
    amplitude ratio (sum of leaked field amplitudes), so the worst-case interferometric power
    error is 2*A_coherent.
    """
    P = math.ceil(N / K)
    n = math.ceil(P / D)
    s = stages(n)
    if topo == "star":
        return 0.0, 0.0
    if topo in ("os", "is"):
        return s * eps, s * math.sqrt(eps)
    if topo == "ds":
        return s * eps ** 2, s * eps
    if topo == "spanke":
        m = stages(D) + stages(P)
        return m * eps ** 2, m * eps
    if topo == "xbar":
        return (P - 1) * eps, (P - 1) * math.sqrt(eps)
    raise ValueError(topo)
