"""Regenerate every dataset, table and figure of the project.

    python main.py              # everything (about 45-60 min on 2 CPU cores)
    python main.py --quick      # reduced sweeps for a smoke test (a few minutes)

All data produced here are SIMULATED from published material parameters; see
documentation/dataset_and_source_report.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import figures as F
from src import measurement_model as mm
from src import ml_models as ml
from src import montecarlo as mc
from src import network_sim as ns
from src import optimisation as op
from src import waveguide as wg
from src import system_dataset as sdg

ROOT = Path(__file__).parent
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
DATA = ROOT / "data" / "processed"


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def main(quick=False):
    for d in (FIG, TAB, DATA):
        d.mkdir(parents=True, exist_ok=True)
    style()
    t0 = time.time()

    # 1. waveguide model and validation
    geo = wg.ADSGeometry()
    res = wg.characterise(geo)
    mode = res.pop("mode")
    x, y, eps = wg.index_map(geo, 1.55)
    paper = dict(neff=1.535, ng=1.77, mfd_x_um=1.5, mfd_y_um=1.2)
    save(F.fig_waveguide(FIG / "fig_waveguide.png", mode, x, y, eps, res, paper), "fig_waveguide.png")
    coupling = {f"mfd_{m}um_dB": wg.fiber_coupling_db(mode, m) for m in (10.4, 2.5)}
    json.dump({**{k: float(v) for k, v in res.items()}, **coupling}, open(TAB / "waveguide_results.json", "w"), indent=2)
    sweep = pd.DataFrame(wg.geometry_sweep(n_samples=30 if quick else 300, seed=0, grid=wg.Grid(dx=0.05, dy=0.025)))
    sweep.to_csv(DATA / "waveguide_geometry_sweep.csv", index=False)
    save(F.fig_wg_sweep(FIG / "fig_wg_sweep.png", sweep), "fig_wg_sweep.png")

    # 2. schematics and analytic charts
    for name, fn in [("fig_architectures.png", F.fig_architectures), ("fig_system.png", F.fig_system),
                     ("fig_workflow.png", F.fig_workflow), ("fig_rule_framework.png", F.fig_rule_framework),
                     ("fig_scaling.png", F.fig_scaling), ("fig_crosstalk_scaling.png", F.fig_crosstalk_scaling),
                     ("fig_eps_tolerance.png", F.fig_eps_tolerance), ("fig_pyrometry.png", F.fig_pyrometry),
                     ("fig_mlp_arch.png", F.fig_mlp_arch)]:
        save(fn(FIG / name), name)

    # 3. rule validation (two-sensor bias, noise bound)
    rows = []
    for port in ("drop", "through"):
        r = ns.Ring(port=port)
        gi = (1.55 / r.fwhm_um) / r.q_intrinsic
        for coh in (False, True):
            for X in (1e-4, 1e-3, 1e-2):
                w, G = ns.two_sensor_worst_bias(X, coh, port, n_off=41, n_phase=16)
                pred = (mm.bias_incoherent(X, G) if not coh else
                        mm.bias_coherent_drop(np.sqrt(X), G, c=1 - gi) if port == "drop" else
                        mm.bias_coherent_through(np.sqrt(X), G, g_i=gi))
                rows.append(dict(port=port, mode="coherent" if coh else "incoherent", X=X,
                                 sim_over_fwhm=w / G, rule_over_fwhm=pred / G, ratio=w / pred))
    bias = pd.DataFrame(rows); bias.to_csv(TAB / "bias_rule_validation.csv", index=False)
    rows = []
    for nsr in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4):
        cfg = ns.SimConfig(arch="ds", s=1, sigma_k=0.0, port="drop", n_temp_draws=100)
        _, en, info = ns.routing_error(cfg, seed=2, noise_sigma_rel=nsr, tau=1e-3)
        rows.append(dict(sigma_rel=nsr, sim_std_K=en.std(ddof=1), n_fits=len(en),
                         crb_K=mm.crb_sigma_lambda(info["W"], info["gamma"], 1.0, nsr, 1e-3) / info["S"]))
    noise = pd.DataFrame(rows); noise.to_csv(TAB / "noise_crb_validation.csv", index=False)
    save(F.fig_rule_validation(FIG / "fig_rule_validation.png", bias, noise), "fig_rule_validation.png")

    # 4. Monte Carlo design-space sweep
    grid = mc.GRID if not quick else dict(arch=("os", "is", "ds"), s=(1, 2, 3), sigma_k=(0.02, 0.05),
                                          rho=(0.5,), q_loaded=(1e5,))
    rec = mc.sweep(n_chips=2 if quick else 8, grid=grid)
    rec.to_csv(DATA / "mc_sensor_records.csv.gz", index=False, compression="gzip")
    summ = mc.summarise(rec); summ.to_csv(DATA / "mc_design_summary.csv", index=False)
    save(F.fig_mc(FIG / "fig_mc.png", summ), "fig_mc.png")
    save(F.fig_mc_bound(FIG / "fig_mc_bound.png", rec), "fig_mc_bound.png")

    # 5. machine learning
    if not quick:
        res_ml, summary, preds = ml.evaluate_all(summ)
        res_ml.to_csv(TAB / "ml_scores_per_fold.csv", index=False)
        summary.to_csv(TAB / "ml_scores_summary.csv", index=False)
        preds.to_csv(TAB / "ml_predictions.csv", index=False)
        tr, va = ml.mlp_learning_curve(summ)
        save(F.fig_ml(FIG / "fig_ml.png", summary, preds, tr, va), "fig_ml.png")

    # 6. system-level design space (D5) and what decides feasibility
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    d5 = sdg.generate(n_rows=2000 if quick else 20000, seed=42)
    d5.to_csv(DATA / "system_design_space.csv.gz", index=False, compression="gzip")
    feat = ["N", "D", "K", "il_sw_db", "eps_db", "prop_db_cm", "route_cm_stage", "coupling_db", "p_laser_dbm",
            "nep_w", "rin_db_hz", "frame_s", "sweep_nm_s", "q_loaded", "dT_range", "dT_tol_mK"]
    X = d5[feat].copy()
    for c in ("nep_w", "q_loaded", "dT_tol_mK", "frame_s", "sweep_nm_s"):
        X[c] = np.log10(X[c])
    X["N"], X["D"] = np.log2(X.N), np.log2(X.D)
    for t in ("star", "os", "is", "ds", "xbar"):
        X["topo_" + t] = (d5.topology == t).astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, d5.feasible.values, test_size=0.25, random_state=0, stratify=d5.feasible.values)
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0).fit(Xtr, ytr)
    pi = permutation_importance(clf, Xte, yte, n_repeats=5, random_state=0)
    imp = pd.DataFrame(dict(feature=X.columns, importance=pi.importances_mean, sd=pi.importances_std))
    imp = imp[imp.importance > 0.002]
    imp.to_csv(TAB / "system_feasibility_importance.csv", index=False)
    save(F.fig_system_dataset(FIG / "fig_system_dataset.png", d5, imp), "fig_system_dataset.png")
    save(F.fig_design_space(FIG / "fig_design_space.png"), "fig_design_space.png")

    # 7. architecture search and design tables
    tabs = []
    for N in (16, 64, 256):
        r = op.search(N, eps=1e-3); r.insert(0, "eps_dB", -30); tabs.append(r[r.feasible].head(5))
    pd.concat(tabs).to_csv(TAB / "architecture_search.csv", index=False)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
