"""Regenerate the project-specific datasets from documented parameters and fixed seeds.

    python generate_dataset.py                 # D1 + D2 + D5 (about 45 min on 2 cores)
    python generate_dataset.py --only D5       # one dataset
    python generate_dataset.py --only D5 --rows 2000   # smaller run

Outputs go to data/processed/; data/processed/MANIFEST.json records, for every file: the
generating function, configuration, seeds, row count, SHA-256, software versions, and the
provenance label of each column. No external dataset is downloaded or reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
CFG = json.loads((ROOT / "config" / "dataset_config.json").read_text())

COLUMNS = {
    "D1": {"t_g1,t_int,t_g2,w,alpha_deg": "synthetic (Latin-hypercube geometry within fabrication tolerances), um/deg",
           "neff,ng,dneff_dT,dlam_dT_pm_per_K,mfd_x_um,mfd_y_um,gamma_sin": "analytical (finite-difference mode solver)"},
    "D2": {"arch,s,sigma_k,rho,q_loaded,config_id,chip,sensor": "synthetic (design grid and random chips)",
           "err_K": "synthetic (worst routing-induced temperature error from the field-level simulation), K",
           "A,X": "synthetic (leaked field amplitude / power computed from the chip's MZI coefficients)",
           "S_um_K,gamma_um": "analytical (ring model), um/K and um"},
    "D5": {"topology,N,D,K and every input in src/system_dataset.PARAMS": "synthetic inputs (Latin hypercube); ranges labelled literature/analytical/synthetic in PARAMS",
           "il_db,p_rx_w,sigma_rel,sigma_T_K,bias_bound_K,bias_p95_K,k_max,*_ok,feasible,elements,stages": "analytical (rules M1-M4, R1-R5)"},
}


def sha256(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions():
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__}


def make_D1():
    from src.waveguide import Grid, geometry_sweep
    c = CFG["D1_waveguide_sweep"]
    g = c.get("grid_um", {})
    df = pd.DataFrame(geometry_sweep(n_samples=c["n_samples"], seed=c["seed"],
                                     grid=Grid(dx=g.get("dx", 0.025), dy=g.get("dy", 0.0125)),
                                     checkpoint=OUT / "waveguide_geometry_sweep.partial.csv"))
    p = OUT / "waveguide_geometry_sweep.csv"; df.to_csv(p, index=False)
    return [p], c


def make_D2():
    from src.montecarlo import summarise, sweep
    c = CFG["D2_network_montecarlo"]
    rec = sweep(n_chips=c["n_chips"], grid={k: tuple(v) for k, v in c["grid"].items()})
    p1 = OUT / "mc_sensor_records.csv.gz"; rec.to_csv(p1, index=False, compression="gzip")
    p2 = OUT / "mc_design_summary.csv"; summarise(rec).to_csv(p2, index=False)
    return [p1, p2], c


def make_D5(rows=None):
    from src.system_dataset import PARAMS, generate
    c = dict(CFG["D5_system_design_space"])
    if rows:
        c["n_rows"] = rows
    df = generate(n_rows=c["n_rows"], seed=c["seed"])
    p = OUT / "system_design_space.csv.gz"; df.to_csv(p, index=False, compression="gzip")
    c["parameter_ranges"] = {k: {"low": v[0], "high": v[1], "scale": v[2], "provenance": v[3], "why": v[4]}
                             for k, v in PARAMS.items()}
    return [p], c


EXISTING = {"D1": (["waveguide_geometry_sweep.csv"], "D1_waveguide_sweep"),
            "D2": (["mc_sensor_records.csv.gz", "mc_design_summary.csv"], "D2_network_montecarlo"),
            "D5": (["system_design_space.csv.gz"], "D5_system_design_space")}


def register(names):
    """Record already-generated files in the manifest without regenerating them."""
    man_path = OUT / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"datasets": {}}
    for name in names:
        files, key = EXISTING[name]
        manifest["datasets"][name] = {
            "registered_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": "files produced by an earlier full run of the same generator; regenerate with --only " + name,
            "config": CFG[key], "columns_provenance": COLUMNS[name],
            "files": [{"path": str((OUT / f).relative_to(ROOT)), "rows": int(len(pd.read_csv(OUT / f))),
                       "sha256": sha256(OUT / f)} for f in files],
            "experimentally_measured": False}
    manifest["software"] = versions()
    man_path.write_text(json.dumps(manifest, indent=2, default=str))


def main(only=None, rows=None):
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"datasets": {}}
    makers = {"D1": make_D1, "D2": make_D2, "D5": lambda: make_D5(rows)}
    for name, fn in makers.items():
        if only and name not in only:
            continue
        t0 = time.time()
        files, cfg = fn()
        manifest["datasets"][name] = {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runtime_s": round(time.time() - t0, 1),
            "config": cfg,
            "columns_provenance": COLUMNS[name],
            "files": [{"path": str(f.relative_to(ROOT)), "rows": int(len(pd.read_csv(f))), "sha256": sha256(f)}
                      for f in files],
            "experimentally_measured": False,
        }
        print(f"{name}: {[str(f.name) for f in files]} in {time.time() - t0:.0f} s")
    manifest["software"] = versions()
    manifest["note"] = ("All datasets are generated by this project's models. Literature inputs are listed in "
                        "data/raw/literature_parameters.csv; no external dataset is redistributed.")
    man_path.write_text(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=["D1", "D2", "D5"])
    ap.add_argument("--rows", type=int, default=None, help="rows for D5")
    ap.add_argument("--register", nargs="*", choices=["D1", "D2", "D5"], help="record existing files only")
    a = ap.parse_args()
    if a.register:
        register(a.register)
    else:
        main(a.only, a.rows)
