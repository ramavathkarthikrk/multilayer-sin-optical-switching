"""Bring measurements from the fabricated thesis chip into the design rules.

Put measured data in `data/raw/measured/` using the templates there (one row per measurement,
provenance column = "experimental"). `design_from_measurements()` then replaces the assumed
element leakage, element loss, ring Q and ring sensitivity by measured statistics and re-runs
the architecture search, so every design rule is re-evaluated with real numbers.

Nothing in this module invents data: if no measured file exists it says so and returns None.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .optimisation import SensorParams, search

MEAS = Path(__file__).resolve().parents[1] / "data" / "raw" / "measured"


def load(kind: str):
    """kind = 'switch_elements' or 'rings'. Ignores the *_TEMPLATE.csv files."""
    files = [f for f in MEAS.glob(f"{kind}*.csv") if "TEMPLATE" not in f.name]
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    bad = df[df.get("provenance", "experimental") != "experimental"]
    if len(bad):
        raise ValueError(f"{len(bad)} rows in {kind} are not labelled 'experimental'")
    return df


def design_from_measurements(N=64, percentile=95):
    sw = load("switch_elements")
    if sw is None:
        print("No measured switch data yet: add data/raw/measured/switch_elements_<chip>.csv")
        return None
    eps = 10 ** (np.percentile(sw.leakage_db, percentile) / 10)
    il = float(sw.insertion_loss_db.mean())
    sp = SensorParams()
    rings = load("rings")
    if rings is not None:
        q = float(np.median(rings.q_loaded))
        sp = SensorParams(S_um_K=float(np.median(rings.S_pm_per_K)) * 1e-6, gamma_um=1.55 / q)
    from .architecture import LinkParams
    res = search(N, eps=eps, sp=sp, lp=LinkParams(il_sw_db=il))
    res.attrs["provenance"] = "analytical rules evaluated with experimental inputs"
    return res
