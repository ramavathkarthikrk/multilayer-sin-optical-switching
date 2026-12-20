"""Physics sanity tests: run with `pytest -q` from the project folder."""
import math

import numpy as np
import pytest

from src import architecture as ar
from src import elements as el
from src import measurement_model as mm
from src import network_sim as ns


def test_mzi_is_lossless_and_unitary():
    M = el.mzi(0.53, 0.47, 1.1)
    assert np.allclose(M.conj().T @ M, np.eye(2), atol=1e-12)


def test_leakage_closed_form_matches_numeric():
    for d1, d2 in [(0.03, -0.01), (-0.02, -0.02), (0.05, 0.01)]:
        num = el.leakage_from_couplers(d1, d2)
        cf = el.leakage_closed_form(d1, d2)
        assert np.allclose(num, cf, rtol=1e-6, atol=1e-12)


def test_perfect_couplers_give_zero_leakage():
    assert np.allclose(el.leakage_closed_form(0.0, 0.0), (0.0, 0.0))


def test_tree_conserves_power_without_errors():
    for s in (1, 3, 5):
        dk = np.zeros((s, 2 ** (s - 1), 2))
        for sel in (0, 2 ** s - 1):
            amp = ns.tree_amplitudes(dk, sel, 1.0, "out")
            assert abs(abs(amp[sel]) - 1) < 1e-12
            assert np.allclose(np.delete(np.abs(amp), sel), 0, atol=1e-12)


def test_ring_linewidth_and_sensitivity():
    r = el.Ring(port="drop")
    assert math.isclose(1.55 / r.fwhm_um, 1e5, rel_tol=1e-6)
    assert 10e-6 < r.sensitivity_um_per_K < 20e-6     # 10-20 pm/K for Si3N4
    lam = np.linspace(1.55 - 2e-4, 1.55 + 2e-4, 40001)
    P = np.abs(r.through(lam, 295.0)) ** 2
    assert P.max() <= 1.0 + 1e-12                      # passive


def test_ideal_network_is_measurement_neutral():
    """No coupler error -> no leakage -> the routed reading equals the direct reading."""
    for arch in ("os", "is", "ds"):
        e, _, _ = ns.routing_error(ns.SimConfig(arch=arch, s=3, sigma_k=0.0, n_temp_draws=2), seed=3)
        assert np.abs(e).max() < 1e-4


def test_incoherent_bias_rule_matches_simulation():
    w, G = ns.two_sensor_worst_bias(1e-3, coherent=False, port="drop", n_off=41)
    assert w / mm.bias_incoherent(1e-3, G) == pytest.approx(1.0, rel=0.05)


def test_dual_tree_crosstalk_is_second_order():
    Xo, Ao = ar.system_crosstalk("os", 64, eps=1e-3)
    Xd, Ad = ar.system_crosstalk("ds", 64, eps=1e-3)
    assert Xd == pytest.approx(Xo * 1e-3) and Ad == pytest.approx(Ao * math.sqrt(1e-3))


def test_switch_tree_beats_passive_combiner_below_3dB_per_stage():
    lp = ar.LinkParams(il_sw_db=1.0)
    assert ar.insertion_loss_db("ds", 64, 1, 1, lp) < ar.insertion_loss_db("star", 64, 1, 1, lp)


def test_crb_scaling():
    a = mm.crb_sigma_lambda(1.0, 1.0, 1.0, 1e-5, 1.0)
    assert mm.crb_sigma_lambda(4.0, 1.0, 1.0, 1e-5, 1.0) == pytest.approx(2 * a)
    assert mm.crb_sigma_lambda(1.0, 1.0, 1.0, 1e-5, 4.0) == pytest.approx(a / 2)
