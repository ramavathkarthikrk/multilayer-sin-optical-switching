"""Monte Carlo design-space sweep (synthetic dataset for the design rules and the ML study).

Each design point (architecture, stages, coupler error, chip correlation, loaded Q) is
simulated on several random chips; for each sensor we keep its worst routing-induced
temperature error over random operating temperature patterns, and its chip-level leak
amplitude A and power X. Coherent light (one narrow laser) and drop-port read-out are used:
the case the two-sensor tests showed to be the relevant (worst realistic) one for rings.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from .network_sim import SimConfig, run_config

GRID = dict(arch=("os", "is", "ds"), s=(1, 2, 3, 4, 5, 6),
            sigma_k=(0.01, 0.02, 0.03, 0.05, 0.08), rho=(0.0, 0.5, 0.9),
            q_loaded=(3e4, 1e5, 3e5))


def sweep(n_chips=8, grid=GRID, coherent=True, port="drop", progress=None):
    rows = []
    keys = list(grid)
    combos = list(itertools.product(*grid.values()))
    t0 = time.time()
    for k, vals in enumerate(combos):
        p = dict(zip(keys, vals))
        cfg = SimConfig(arch=p["arch"], s=p["s"], sigma_k=p["sigma_k"], rho=p["rho"],
                        q_loaded=p["q_loaded"], coherent=coherent, port=port)
        seed0 = 1000 * k
        for r in run_config(cfg, n_chips=n_chips, seed0=seed0):
            rows.append({**p, "config_id": k, **r})
        if progress and (k + 1) % 50 == 0:
            progress(k + 1, len(combos), time.time() - t0)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame):
    """Per design point: 95th-percentile and max error over all sensors of all chips."""
    g = df.groupby(["config_id", "arch", "s", "sigma_k", "rho", "q_loaded"])
    out = g.agg(err_p95_K=("err_K", lambda x: np.percentile(x, 95)),
                err_max_K=("err_K", "max"),
                A_p95=("A", lambda x: np.percentile(x, 95)),
                X_p95=("X", lambda x: np.percentile(x, 95)),
                gamma_um=("gamma_um", "first"), S_um_K=("S_um_K", "first"),
                n_sensors=("sensor", "count")).reset_index()
    out["n_ports"] = 2 ** out["s"]
    return out
