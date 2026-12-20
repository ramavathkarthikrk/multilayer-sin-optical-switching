"""Publication figures. Each function draws one figure from data or models and saves it.

Colour per architecture is fixed across all figures (Okabe-Ito, colour-vision safe), and every
architecture also has its own marker and a direct label, so the figures read in greyscale.
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle

ARCH_COLOR = {"ds": "#0072B2", "os": "#E69F00", "is": "#CC79A7", "star": "#7F7F7F",
              "xbar": "#56B4E9", "spanke": "#009E73"}
ARCH_MARK = {"ds": "o", "os": "s", "is": "^", "star": "x", "xbar": "D", "spanke": "v"}
ARCH_NAME = {"ds": "dual tree (DS)", "os": "output tree (OS)", "is": "input tree (IS)",
             "star": "passive star", "xbar": "crossbar", "spanke": "Spanke"}
GREY = "#6B6B6B"


# ------------------------------------------------------------------ schematic helpers
def _box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#333333", fs=7, lw=0.8, style="round,pad=0.02"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, p, q, color="#333333", lw=0.8, style="-|>", ms=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def _ring(ax, x, y, r=0.12, color="#333333"):
    """Ring drawn as an open circular marker, so it stays round whatever the axes' aspect."""
    ax.plot([x], [y], "o", ms=60 * r, mfc="white", mec=color, mew=1.0, zorder=3)


def _tree(ax, x0, ys, x1, color, direction="in", label_elements=True):
    """Binary tree of 2x2 switch elements between one node at x0 (direction 'in') and leaves at ys."""
    n = len(ys)
    s = int(math.log2(n))
    level = list(ys)
    xs = np.linspace(x1, x0, s + 1)
    for k in range(s):
        nxt = []
        for i in range(0, len(level), 2):
            ym = (level[i] + level[i + 1]) / 2
            for yy in (level[i], level[i + 1]):
                ax.plot([xs[k], xs[k + 1]], [yy, ym], color=color, lw=0.8)
            ax.add_patch(Rectangle((xs[k + 1] - 0.06, ym - 0.06), 0.12, 0.12, fc=color, ec="none"))
            nxt.append(ym)
        level = nxt
    return level[0]


def fig_architectures(path):
    """Schematic of the five sensor-to-detector topologies for n = 4 sensors and one detector."""
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5))
    titles = ["(a) Passive star", "(b) Output tree (OS)", "(c) Input tree (IS)", "(d) Dual tree (DS)"]
    ys = [0.6, 1.2, 1.8, 2.4]
    for ax, t, arch in zip(axes, titles, ["star", "os", "is", "ds"]):
        ax.set_xlim(0, 4); ax.set_ylim(0.1, 3.0); ax.axis("off")
        ax.set_title(t, fontsize=7, loc="left")
        col = ARCH_COLOR[arch]
        _box(ax, 0.02, 1.35, 0.55, 0.5, "", fc="#F2F2F2")
        ax.text(0.3, 1.1, "laser", ha="center", va="top", fontsize=7)
        _box(ax, 3.45, 1.35, 0.53, 0.5, "PD", fc="#F2F2F2")
        # input side
        if arch in ("is", "ds"):
            root = _tree(ax, 0.6, ys, 1.55, col, "in")
            ax.plot([0.57, 0.6], [1.6, root], color=col, lw=0.8)
        else:
            for y in ys:
                ax.plot([0.57, 1.55], [1.6, y], color=GREY, lw=0.6, ls="--")
        for y in ys:
            _ring(ax, 1.8, y, 0.15)
            ax.plot([1.55, 1.65], [y, y], color="#333333", lw=0.8)
            ax.plot([1.95, 2.45], [y, y], color="#333333", lw=0.8)
        # output side
        if arch in ("os", "ds"):
            root = _tree(ax, 3.4, ys, 2.45, col, "out")
            ax.plot([3.4, 3.45], [root, 1.6], color=col, lw=0.8)
        else:
            for y in ys:
                ax.plot([2.45, 3.45], [y, 1.6], color=GREY, lw=0.6, ls="--")
        ax.text(1.8, 2.75, "ring sensors", ha="center", fontsize=7)
    fig.text(0.01, 0.02, "Squares: 2x2 MZI switch elements. Dashed: passive splitter/combiner "
             "(10 log10 n dB each way).", fontsize=7, color=GREY)
    fig.savefig(path)
    return fig


def fig_system(path):
    """Proposed system: N ring thermometers on TriPleX ADS, WDM-K per port, DS trees, D detectors."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.7); ax.axis("off")
    _box(ax, 0.05, 1.75, 1.3, 0.7, "swept laser\n+ λ reference", fc="#F2F2F2")
    _box(ax, 1.5, 1.8, 0.7, 0.6, "1:D\nsplit", fc="#FFFFFF")
    _arrow(ax, (1.35, 2.1), (1.5, 2.1))
    col = ARCH_COLOR["ds"]
    for d, yc in enumerate([3.1, 1.0]):
        _arrow(ax, (2.2, 2.1), (2.6, yc))
        ys = [yc - 0.6, yc - 0.2, yc + 0.2, yc + 0.6]
        root = _tree(ax, 2.6, ys, 3.8, col)
        for y in ys:
            ax.plot([3.8, 4.2], [y, y], color="#333333", lw=0.8)
            for k in range(3):
                _ring(ax, 4.45 + 0.42 * k, y + 0.0, 0.13, color=["#333333", "#555555", "#777777"][k])
            ax.plot([4.2, 5.55], [y, y], color="#333333", lw=0.5)
            ax.plot([5.55, 6.0], [y, y], color="#333333", lw=0.8)
        root = _tree(ax, 7.2, ys, 6.0, col)
        _box(ax, 7.5, yc - 0.3, 0.9, 0.6, f"PD {d + 1}", fc="#F2F2F2")
        _arrow(ax, (7.2, yc), (7.5, yc))
        _arrow(ax, (8.4, yc), (8.8, 2.1))
    _box(ax, 8.8, 1.8, 1.1, 0.6, "fit + calib.\n-> T_1..T_N", fc="#FFFFFF")
    ax.text(3.2, 3.85, "1 × n input tree", ha="center", fontsize=7, color=col)
    ax.text(4.9, 4.3, "K rings per port (WDM)\nTriPleX ADS, R = 100 µm", ha="center", fontsize=7)
    ax.text(6.6, 3.85, "n × 1 output tree", ha="center", fontsize=7, color=col)
    ax.text(5.0, 0.05, "N = K x n x D sensors; both trees of a detector are set to the same port "
            "(deterministic routing); 2D(n-1) MZI elements", ha="center", fontsize=7, color=GREY)
    fig.savefig(path)
    return fig


def fig_workflow(path):
    """Modelling workflow: data -> waveguide model -> device -> network -> estimator -> rules -> ML."""
    fig, ax = plt.subplots(figsize=(7.2, 1.7))
    ax.set_xlim(0, 10); ax.set_ylim(0.45, 2.0); ax.axis("off")
    steps = [("Inputs", "Sellmeier, dn/dT,\nADS stack"),
             ("Modes", "n_eff, n_g,\ndn/dT, MFD"),
             ("Devices", "ring (S, Γ),\nMZI errors"),
             ("Network", "OS/IS/DS/star:\nloss, leakage"),
             ("Read-out", "noise, fit,\ncalibration"),
             ("Rules", "closed forms\nM1–M9, R1–R9"),
             ("Checks", "Monte Carlo;\nML surrogates")]
    w, step = 1.28, 1.43
    for i, (a, b) in enumerate(steps):
        x = 0.02 + i * step
        _box(ax, x, 0.55, w, 1.35, "", fc="#EAF2F8" if i == 5 else "#FFFFFF")
        ax.text(x + w / 2, 1.58, a, ha="center", va="center", fontsize=7, weight="bold")
        ax.text(x + w / 2, 0.95, b, ha="center", va="center", fontsize=7, color=GREY)
        if i < len(steps) - 1:
            _arrow(ax, (x + w, 1.22), (x + step, 1.22))
    fig.savefig(path)
    return fig


def fig_rule_framework(path):
    """Decision flow that turns requirements into an architecture."""
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 10); ax.set_ylim(0.5, 5.1); ax.axis("off")
    B = [(0.2, 3.9, "Requirements\nN, dT_bias, sigma_T,\nframe time, T range"),
         (2.7, 3.9, "R8 read-out\ndrop port or critical\ncoupling (not over-\ncoupled through port)"),
         (5.2, 3.9, "R4 WDM\nK <= FSR /\n(S dT_range + guard)"),
         (7.7, 3.9, "R5 timing\nn <= frame x sweep\nspeed / window"),
         (7.7, 1.9, "R1 power\nσ_T(IL, n) ≤ target\n→ N_max per detector"),
         (5.2, 1.9, "R2 crosstalk\nA ≤ 2cSδT/Γ:\nOS/IS need ε ≤ (·)²,\nDS only ε ≤ (·)"),
         (2.7, 1.9, "R3 fabrication\nsigma_k from eps\n(chip correlation rho)"),
         (0.2, 1.9, "Choose topology\nfewest elements that\npass R1-R5;\nDS if R2 fails for OS")]
    for x, y, t in B:
        _box(ax, x, y, 2.1, 1.1, t, fs=7)
    for (x0, y0, _), (x1, y1, _) in zip(B[:-1], B[1:]):
        if y0 == y1:
            _arrow(ax, (x0 + 2.1, y0 + 0.55) if x1 > x0 else (x0, y0 + 0.55),
                   (x1, y1 + 0.55) if x1 > x0 else (x1 + 2.1, y1 + 0.55))
        else:
            _arrow(ax, (x0 + 1.05, y0), (x1 + 1.05, y1 + 1.1))
    ax.text(5.0, 1.05, "Pyrometry branch (R6): differential loss and radiance-weighted crosstalk set "
            "the limits;\nintensity sensors (R7): loss repeatability and reference-arm routing.",
            ha="center", fontsize=7, color=GREY)
    fig.savefig(path)
    return fig


# ------------------------------------------------------------------ analytic design charts
def _arch_lines(ax, xs, ydict, archs, label_end=True):
    for a in archs:
        ax.plot(xs, ydict[a], marker=ARCH_MARK[a], ms=3.5, lw=1.4 if a == "ds" else 1.0,
                color=ARCH_COLOR[a], label=ARCH_NAME[a])


def fig_scaling(path, lp=None):
    """(a) insertion loss vs N, (b) switch elements vs N, (c) stages vs N."""
    from .architecture import LinkParams, element_count, insertion_loss_db, stages
    lp = lp or LinkParams()
    Ns = 2 ** np.arange(1, 11)
    archs = ["star", "os", "is", "ds", "xbar"]
    il = {a: [insertion_loss_db(a, N, 1, 1, lp) for N in Ns] for a in archs}
    el = {a: [max(element_count(a, N, 1, 1), 0.7) for N in Ns] for a in archs if a != "star"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    _arch_lines(ax, Ns, il, archs)
    ax.set_xscale("log", base=2); ax.set_xlabel("Sensors N (one detector)"); ax.set_ylabel("Worst-path loss (dB)")
    ax.set_title("Loss: trees grow as log N, crossbar as N", fontsize=8)
    ax.set_ylim(0, 60)
    ax = axes[1]
    _arch_lines(ax, Ns, el, [a for a in archs if a != "star"])
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("Sensors N"); ax.set_ylabel("MZI elements")
    ax.set_title("Hardware: DS doubles the tree", fontsize=8)
    ax = axes[2]
    Ks = [1, 2, 4]
    for K, ls in zip(Ks, ["-", "--", ":"]):
        yv = [stages(int(math.ceil(N / K))) for N in Ns]
        ax.plot(Ns, yv, ls=ls, color=ARCH_COLOR["ds"], lw=1.2)
        ax.text(Ns[-1] * 1.25, yv[-1], f"K = {K}", fontsize=7, va="center", color=ARCH_COLOR["ds"])
    ax.set_xscale("log", base=2); ax.set_xlabel("Sensors N"); ax.set_ylabel("Stages per tree")
    ax.set_title("Stages = log2(N / K D)", fontsize=8)
    ax.text(0.03, 0.97, "K rings per port (WDM)", transform=ax.transAxes, fontsize=7, va="top", color=GREY)
    ax.set_xlim(1.6, Ns[-1] * 3.5)
    for a in axes:
        a.set_xticks([2, 8, 32, 128, 512]); a.set_xticklabels(["2", "8", "32", "128", "512"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    return fig


def fig_crosstalk_scaling(path, eps_db=-30.0):
    """System crosstalk vs N: incoherent leaked power X and coherent amplitude A (as 20log10)."""
    from .architecture import system_crosstalk
    eps = 10 ** (eps_db / 10)
    Ns = 2 ** np.arange(1, 11)
    archs = ["os", "ds", "xbar"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, idx, ttl in ((axes[0], 0, "Incoherent: leaked power X"), (axes[1], 1, "Coherent: leaked field A (20 log10)")):
        for a in archs:
            v = [system_crosstalk(a, N, 1, 1, eps)[idx] for N in Ns]
            v = 10 * np.log10(v) if idx == 0 else 20 * np.log10(v)
            ax.plot(Ns, v, marker=ARCH_MARK[a], ms=3.5, color=ARCH_COLOR[a], lw=1.4 if a == "ds" else 1.0,
                    label=ARCH_NAME[a] if a != "os" else "OS or IS tree")
        ax.set_xscale("log", base=2); ax.set_xticks([2, 8, 32, 128, 512]); ax.set_xticklabels(["2", "8", "32", "128", "512"])
        ax.set_xlabel("Sensors N"); ax.set_title(ttl, fontsize=8)
    axes[0].set_ylabel("System crosstalk (dB)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    axes[1].text(0.02, 0.96, f"element leakage ε = {eps_db:.0f} dB", transform=axes[1].transAxes, fontsize=7,
                 color=GREY, va="top")
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_eps_tolerance(path, S=14.19e-6, gamma=15.5e-6, c=0.9685):
    """Design chart: largest element leakage eps that keeps the coherent bias below dT_tol."""
    Ns = 2 ** np.arange(1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, arch in zip(axes, ["os", "ds"]):
        for dT, ls in zip([0.1, 0.01, 0.001], ["-", "--", ":"]):
            Amax = 2 * c * S * dT / gamma
            s = np.log2(Ns)
            eps = (Amax / s) ** 2 if arch == "os" else Amax / s
            ax.plot(Ns, 10 * np.log10(eps), ls=ls, color=ARCH_COLOR[arch], lw=1.3, label=f"δT = {dT:g} K")
        ax.axhspan(-40, -20, color="#DDDDDD", alpha=0.5, lw=0)
        ax.set_xscale("log", base=2); ax.set_xticks([2, 8, 32, 128, 512]); ax.set_xticklabels(["2", "8", "32", "128", "512"])
        ax.set_xlabel("Sensors N per detector")
        ax.set_title(("Output/input tree (OS, IS): ε ≤ (A/log2 N)²" if arch == "os"
                      else "Dual tree (DS): ε ≤ A/log2 N"), fontsize=8)
    axes[0].set_ylabel("Max element leakage ε (dB)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    axes[0].set_ylim(-75, 0)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_pyrometry(path):
    """(a) thermal power per single-mode channel vs T, with detector floor after a switch tree;
    (b) differential-loss stability needed for 1 K; (c) crosstalk bias from a hotter neighbour."""
    from .measurement_model import planck_single_mode_power, two_colour_sensitivity, two_colour_crosstalk_bias
    T = np.linspace(500, 2000, 200)
    P = np.array([planck_single_mode_power(t, 1.5, 1.6) for t in T])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    ax.semilogy(T - 273.15, P * 1e9, color="#333333", lw=1.4)
    for N, ls, dy in ((16, "--", 0.25), (1024, ":", 3.0)):
        floor = 1e-12 * np.sqrt(1e3) * 10 ** ((2 * 1.3 + math.log2(N) * 0.3) / 10) * 10  # SNR 10 in 1 kHz
        ax.axhline(floor * 1e9, ls=ls, color=ARCH_COLOR["os"], lw=1.0)
        ax.text(230, floor * 1e9 * dy, f"needed, N = {N}", fontsize=7, color=GREY, va="center")
    ax.set_xlabel("Target temperature (°C)"); ax.set_ylabel("Power in one mode, 1.5–1.6 µm (nW)")
    ax.set_title("Single-mode thermal signal", fontsize=8)
    ax = axes[1]
    for l1, l2, ls in ((1.3, 1.55, "-"), (1.5, 1.6, "--")):
        s = two_colour_sensitivity(T, l1, l2)
        ax.semilogy(T - 273.15, 4.343 * s * 1.0, ls=ls, color="#333333", lw=1.3, label=f"{l1}/{l2} µm")
    ax.set_xlabel("Target temperature (°C)"); ax.set_ylabel("Allowed loss-tilt drift (dB)")
    ax.set_title("Loss tilt allowed for 1 K", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    ax = axes[2]
    dTs = np.linspace(0, 400, 41)
    for X_db, ls in ((-30, "-"), (-40, "--"), (-50, ":")):
        b = [two_colour_crosstalk_bias(1273.15, 1273.15 + d, 1.3, 1.55, 10 ** (X_db / 10)) for d in dTs]
        ax.semilogy(dTs, np.maximum(b, 1e-4), ls=ls, color=ARCH_COLOR["os"], lw=1.3, label=f"X = {X_db} dB")
    ax.set_xlabel("Neighbour hotter by (K)"); ax.set_ylabel("Bias of 1000 °C reading (K)")
    ax.set_title("Hot neighbours dominate leakage", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    return fig


# ------------------------------------------------------------------ validation and data figures
def fig_rule_validation(path, bias_df, noise_df):
    """(a,b) crosstalk bias: two-sensor simulation vs rules M2-M4; (c) noise: fit std vs CRB."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, port, ttl in ((axes[0], "drop", "Drop port: rules bound the error"),
                          (axes[1], "through", "Over-coupled through port fails")):
        for mode, col, mk in (("incoherent", "#555555", "s"), ("coherent", ARCH_COLOR["ds"], "o")):
            d = bias_df[(bias_df.port == port) & (bias_df["mode"] == mode)]
            ax.loglog(d.X, d.rule_over_fwhm, color=col, lw=1.2, ls="-")
            ax.loglog(d.X, d.sim_over_fwhm, mk, color=col, ms=5, mfc="white" if mode == "incoherent" else col,
                      label=f"{mode}: simulation")
        ax.set_xlabel("Leaked power fraction X"); ax.set_title(ttl, fontsize=8)
    axes[0].set_ylabel("Worst resonance shift / FWHM")
    axes[0].plot([], [], color="#333333", lw=1.2, label="analytic rule (lines)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    ax = axes[2]
    ax.loglog(noise_df.sigma_rel, noise_df.crb_K * 1e3, color="#333333", lw=1.2, label="Cramér–Rao bound (M1)")
    ax.loglog(noise_df.sigma_rel, noise_df.sim_std_K * 1e3, "o", color=ARCH_COLOR["ds"], ms=5, label="fitted, simulated")
    ax.set_xlabel("Relative noise density (1/√Hz)"); ax.set_ylabel("Temperature noise (mK)")
    ax.set_title("Fit reaches the noise bound", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_mc(path, summ, rho=0.5, q=1e5):
    """Monte Carlo: 95th-percentile routing error vs ports per detector, by architecture and
    coupler error, against the first-order bound."""
    import pandas as pd
    d = summ[(summ.rho == rho) & (summ.q_loaded == q)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    sks = sorted(d.sigma_k.unique())
    shades = dict(zip(sks, np.linspace(0.35, 1.0, len(sks))))
    for ax, arch in zip(axes, ["os", "is", "ds"]):
        for sk in [0.01, 0.03, 0.08]:
            e = d[(d.arch == arch) & (d.sigma_k == sk)].sort_values("n_ports")
            col = ARCH_COLOR[arch]
            ls = {0.01: ":", 0.03: "--", 0.08: "-"}[sk]
            ax.loglog(e.n_ports, e.err_p95_K * 1e3, marker=ARCH_MARK[arch], ms=3.5, ls=ls, color=col,
                      label=f"σκ = {sk}")
        ax.axhline(10, color=GREY, lw=0.8, ls="-.")
        ax.set_xscale("log", base=2); ax.set_xticks([2, 8, 32]); ax.set_xticklabels(["2", "8", "32"])
        ax.set_xlabel("Ports per detector n"); ax.set_title(ARCH_NAME[arch], fontsize=8)
    axes[0].set_ylabel("95th-percentile bias (mK)")
    axes[0].text(2.1, 12, "10 mK", fontsize=7, color=GREY)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_mc_bound(path, rec):
    """Per-sensor error vs the chip's own first-order bound A*Gamma/(2cS)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    c = 0.9685
    for arch in ["os", "is", "ds"]:
        r = rec[rec.arch == arch].sample(min(4000, (rec.arch == arch).sum()), random_state=0)
        bound = r.A * r.gamma_um / (2 * c) / r.S_um_K
        ax.loglog(bound * 1e3, np.maximum(r.err_K, 1e-7) * 1e3, ARCH_MARK[arch], ms=2, alpha=0.35,
                  color=ARCH_COLOR[arch], label=ARCH_NAME[arch], mec="none" if arch != "is" else None)
    lims = [1e-4, 1e3]
    ax.plot(lims, lims, color="#333333", lw=1.0)
    ax.text(2e-3, 6e-3, "error = bound", fontsize=7, rotation=37, color="#333333")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("First-order bound (mK)"); ax.set_ylabel("Simulated error (mK)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", markerscale=3)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_waveguide(path, mode, x, y, eps, ours, paper):
    """(a) ADS cross-section with the TE00 intensity; (b) our values vs the published ones."""
    fig = plt.figure(figsize=(7.2, 2.6))
    ax = fig.add_axes([0.07, 0.18, 0.45, 0.72])
    n = np.sqrt(eps)
    ax.pcolormesh(x, y * 1e3, n.T, cmap="Greys", shading="auto", vmin=1.40, vmax=2.05)
    I = mode.field.T ** 2
    cs = ax.contour(x, y * 1e3, I, levels=[np.exp(-2), 0.5, 0.9], colors=[ARCH_COLOR["ds"]], linewidths=0.8)
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-700, 1050)
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (nm)")
    ax.set_title("ADS cross-section and TE00 mode, 1550 nm", fontsize=8)
    ax.text(0.95, 120, "Si3N4 175 nm\nSiO2 100 nm\nSi3N4 75 nm", fontsize=7, va="center")
    ax2 = fig.add_axes([0.74, 0.18, 0.24, 0.72])
    names = ["n_eff", "n_g", "MFD x (µm)", "MFD y (µm)"]
    ov = [ours[k] for k in ("neff", "ng", "mfd_x_um", "mfd_y_um")]
    pv = [paper[k] for k in ("neff", "ng", "mfd_x_um", "mfd_y_um")]
    ratio = np.array(ov) / np.array(pv)
    yy = np.arange(len(names))[::-1]
    ax2.axvline(1.0, color=GREY, lw=0.8)
    ax2.plot(ratio, yy, "o", color=ARCH_COLOR["ds"], ms=5)
    ax2.set_yticks(yy); ax2.set_yticklabels([f"{nm}\n{o:.3f} vs {p:.3f}" for nm, o, p in zip(names, ov, pv)])
    ax2.set_xlim(0.7, 1.1); ax2.set_xlabel("This model / published")
    ax2.set_title("Index agrees; mode is smaller", fontsize=8)
    ax2.spines["left"].set_visible(False)
    fig.savefig(path)
    return fig


def fig_wg_sweep(path, df):
    """Distributions of the ring sensitivity and group index over fabrication tolerances, and
    the correlation of inputs and outputs."""
    fig = plt.figure(figsize=(7.2, 2.8))
    ax1 = fig.add_axes([0.07, 0.2, 0.2, 0.68]); ax2 = fig.add_axes([0.33, 0.2, 0.2, 0.68])
    ax3 = fig.add_axes([0.63, 0.2, 0.33, 0.72])
    ax1.hist(df.dlam_dT_pm_per_K, bins=25, color=ARCH_COLOR["ds"], alpha=0.85)
    ax1.set_xlabel("Ring shift S (pm/K)"); ax1.set_ylabel("Geometries"); ax1.set_title("Sensitivity", fontsize=8)
    ax2.hist(df.ng, bins=25, color="#777777", alpha=0.85)
    ax2.set_xlabel("Group index n_g"); ax2.set_title("Group index", fontsize=8)
    cols = ["t_g1", "t_int", "t_g2", "w", "alpha_deg", "neff", "ng", "dlam_dT_pm_per_K", "gamma_sin"]
    lab = ["t_g1", "t_int", "t_g2", "w", "angle", "n_eff", "n_g", "S", "Γ_SiN"]
    C = df[cols].corr().values
    im = ax3.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax3.text(j, i, f"{C[i, j]:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=6.5 if False else 7,
                     color="white" if abs(C[i, j]) > 0.6 else "#222222")
    ax3.set_xticks(range(len(cols))); ax3.set_xticklabels(lab, rotation=90, fontsize=7)
    ax3.set_yticks(range(len(cols))); ax3.set_yticklabels(lab, fontsize=7)
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.02, ticks=[-1, 0, 1]); cb.set_label("Pearson r")
    ax3.set_title("Correlations", fontsize=8)
    fig.savefig(path)
    return fig


def fig_ml(path, summary, preds, tr_loss, va_loss):
    """(a) MAE per model and split; (b) predicted vs simulated on the larger-network test;
    (c) MLP training and validation loss."""
    models = ["phys+1", "lr", "rf", "svr", "mlp", "hybrid"]
    names = {"phys+1": "physics+1", "lr": "linear", "rf": "random forest", "svr": "SVR", "mlp": "MLP", "hybrid": "hybrid"}
    splits = [("interp", "interpolation (5-fold)"), ("extrap_s", "larger network (n = 64)"), ("extrap_sk", "worse couplers")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    ax = axes[0]
    w = 0.26
    for k, (sp, lab) in enumerate(splits):
        v = [summary[(summary.split == sp) & (summary.model == m)].MAE.values[0] for m in models]
        ax.barh(np.arange(len(models)) + (k - 1) * w, v, height=w, color=["#333333", "#888888", "#CCCCCC"][k],
                edgecolor="#333333", lw=0.4, label=lab)
    ax.set_yticks(range(len(models))); ax.set_yticklabels([names[m] for m in models])
    ax.invert_yaxis(); ax.set_xlabel("MAE of log10(error)"); ax.set_title("Test error by model", fontsize=8)
    h, l = ax.get_legend_handles_labels()
    ax = axes[1]
    p = preds[preds.split == "extrap_s"]
    for m, col, mk in (("phys+1", "#333333", "s"), ("rf", ARCH_COLOR["os"], "^"), ("hybrid", ARCH_COLOR["ds"], "o")):
        q = p[p.model == m]
        ax.plot(q.y_true, q.y_pred, mk, ms=3, color=col, alpha=0.7, label=names[m])
    lo, hi = p.y_true.min() - 0.3, p.y_true.max() + 0.3
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8)
    ax.set_xlabel("Simulated log10(err / K)"); ax.set_ylabel("Predicted log10(err / K)")
    ax.set_title("Test on n = 64 (unseen size)", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper left", markerscale=1.5)
    ax = axes[2]
    ep = np.arange(1, len(tr_loss) + 1)
    ax.semilogy(ep, tr_loss, color="#333333", lw=1.0, label="training")
    ax.semilogy(ep, va_loss, color=ARCH_COLOR["ds"], lw=1.0, label="validation")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE of log10(error)")
    ax.set_title("MLP learning curve", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.legend(h, l, loc="lower left", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.02, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    return fig


def fig_mlp_arch(path, n_in=7, hidden=(32, 32)):
    """Diagram of the MLP used as a surrogate."""
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.axis("off"); ax.set_xlim(-0.6, 3.6); ax.set_ylim(-1.4, 9.6)
    layers = [n_in, 8, 8, 1]
    labels_in = ["OS", "IS", "DS", "s", "log σκ", "ρ", "log Q"]
    xs = [0, 1.2, 2.4, 3.3]
    pos = []
    for li, (x, n) in enumerate(zip(xs, layers)):
        ys = np.linspace(9 - (9 - 0) * 0.5 * (1 - n / 8), 0 + 9 * 0.5 * (1 - n / 8), n) if n > 1 else [4.5]
        pos.append([(x, yv) for yv in ys])
    for a, b in zip(pos[:-1], pos[1:]):
        for (x0, y0) in a:
            for (x1, y1) in b:
                ax.plot([x0, x1], [y0, y1], color="#BBBBBB", lw=0.3, zorder=1)
    for li, p in enumerate(pos):
        for k, (x, yv) in enumerate(p):
            ax.plot(x, yv, "o", ms=6, mfc="white", mec=ARCH_COLOR["ds"] if li in (1, 2) else "#333333", zorder=3)
            if li == 0:
                ax.text(x - 0.15, yv, labels_in[k], ha="right", va="center", fontsize=7)
    ax.text(3.45, 4.5, "log10\nerror", va="center", fontsize=7)
    ax.text(1.2, -1.1, f"{hidden[0]} ReLU", ha="center", fontsize=7, color=ARCH_COLOR["ds"])
    ax.text(2.4, -1.1, f"{hidden[1]} ReLU", ha="center", fontsize=7, color=ARCH_COLOR["ds"])
    ax.text(1.8, 9.3, "(8 of 32 units drawn per hidden layer)", ha="center", fontsize=7, color=GREY)
    fig.savefig(path)
    return fig


def fig_design_space(path, eps_db=np.arange(-60, -14, 2.0), Ns=(16, 32, 64, 128, 256, 512, 1024)):
    """(a) largest N on one detector vs element leakage (bias + noise rules), single vs dual tree;
    (b) fewest switch elements meeting all rules vs N, per topology (search over K and D)."""
    from .optimisation import evaluate, n_max, search
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axes[0]
    for arch in ("os", "ds"):
        for K, ls in ((1, "-"), (2, "--")):
            nm = [max(n_max(arch, 10 ** (e / 10), D=1, K=K), 0.7) for e in eps_db]
            ax.semilogy(eps_db, nm, ls=ls, color=ARCH_COLOR[arch], lw=1.3,
                        label=f"{'single tree (OS/IS)' if arch == 'os' else 'dual tree (DS)'}, K = {K}")
    ax.axvspan(-40, -20, color="#DDDDDD", alpha=0.5, lw=0)
    ax.set_xlabel("Element leakage ε (dB)"); ax.set_ylabel("Max sensors on one detector")
    ax.set_title("δT_b = σ_T = 10 mK, 1 s frame", fontsize=8)
    ax.set_ylim(0.7, 5000)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax = axes[1]
    Dl = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    for topo in ("os", "ds"):
        for e_db, ls in ((-30, "-"), (-40, "--")):
            dmin = []
            for N in Ns:
                r = search(N, eps=10 ** (e_db / 10), topos=(topo,), D_list=Dl, K_list=(1, 2))
                f = r[r.feasible]
                dmin.append(f.D.min() if len(f) else np.nan)
            ax.loglog(Ns, dmin, marker=ARCH_MARK[topo], ms=4, ls=ls, color=ARCH_COLOR[topo],
                      lw=1.3 if topo == "ds" else 1.0, label=f"{'OS/IS' if topo == 'os' else 'DS'}, ε = {e_db} dB")
    ax.set_xscale("log", base=2); ax.set_xticks(list(Ns)); ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("Sensors N"); ax.set_ylabel("Fewest detectors that meet all rules")
    ax.set_title("Detector sharing allowed by the rules", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_system_dataset(path, d5, importance):
    """D5: (a) noise vs total loss, coloured by detector NEP; (b) share of feasible designs per
    topology and which rule fails; (c) permutation importance of inputs for feasibility."""
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axes[0]
    d = d5[d5.topology == "ds"].sample(min(3000, (d5.topology == "ds").sum()), random_state=0)
    sc = ax.scatter(d.il_db, d.sigma_T_K * 1e3, c=np.log10(d.nep_w), s=3, cmap="viridis", alpha=0.6, lw=0)
    ax.set_yscale("log"); ax.set_xlabel("Laser-to-detector loss (dB)"); ax.set_ylabel("Noise σ_T (mK)")
    ax.set_title("Uncertainty vs loss (dual tree)", fontsize=8)
    cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("log10 NEP (W/√Hz)")
    ax = axes[1]
    topos = ["star", "os", "is", "ds", "xbar"]
    fails = ["wdm_ok", "sweep_ok", "noise_ok", "bias_ok"]
    labels = {"wdm_ok": "WDM (R4)", "sweep_ok": "sweep time (R5)", "noise_ok": "noise (R1)", "bias_ok": "bias (R2)"}
    feas = [d5[d5.topology == t].feasible.mean() for t in topos]
    ax.bar(range(len(topos)), feas, color=[ARCH_COLOR[t] for t in topos], edgecolor="#333333", lw=0.4)
    for i, t in enumerate(topos):
        ax.text(i, feas[i] + 0.01, f"{feas[i]:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(topos))); ax.set_xticklabels(["star", "OS", "IS", "DS", "xbar"])
    ax.set_ylabel("Share of designs meeting all rules"); ax.set_ylim(0, max(feas) * 1.25 + 0.02)
    ax.set_title("Feasible share by topology", fontsize=8)
    ax = axes[2]
    imp = importance.sort_values("importance")
    ax.barh(imp.feature, imp.importance, color="#777777")
    ax.set_xlabel("Drop in accuracy when shuffled"); ax.set_title("What decides feasibility", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path)
    return fig
