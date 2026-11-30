"""The verification checks of the README, run as tests (python -m pytest)."""
import numpy as np
import pytest

from conftest import load


@pytest.fixture(scope="module")
def s01():
    return load("01_column_homogeneous.py")


def test_hand_assembly_and_scikit_fem_match_exact_column(s01):
    L, K, h0, hL = 5.0, 1e-4, 3.0, 0.0
    z_m, h_m, _ = s01.solve_manual(L, K, h0, hL, 20)
    z_s, h_s = s01.solve_skfem(L, K, h0, hL, 20)
    exact = lambda z: h0 + (hL - h0) * z / L
    assert np.max(np.abs(h_m - exact(z_m))) < 1e-12
    assert np.max(np.abs(h_s - exact(z_s))) < 1e-12


def test_three_element_global_matrix(s01):
    _, _, A = s01.solve_manual(3.0, 1.0, 3.0, 0.0, 3)
    assert np.allclose(A, [[1, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 1]])


@pytest.mark.parametrize("z_interface", [None, 7.3])
def test_layered_column_matches_series_resistances(z_interface):
    s02 = load("02_column_blanket_uplift.py")
    d_sand, d_clay, k_sand, k_clay, dh = 8.0, 2.0, 1e-4, 1e-8, 3.0
    z, h, _, z_int = s02.solve_column(d_sand, d_clay, k_sand, k_clay, dh, n_elem=50, z_interface=z_interface)
    h_ex, _, _ = s02.exact_column(z, d_sand, d_clay, k_sand, k_clay, dh, z_int)
    tol = 1e-9 if z_interface is None else 0.05 * dh   # interface inside an element: first-order error
    assert np.max(np.abs(h - h_ex)) < tol


def test_full_screen_well_matches_thiem():
    s04 = load("04_well_screen_radial.py")
    full = s04.solve_well(s04.build_mesh(True), True)
    r = full["mesh"].p[0]
    assert np.max(np.abs(full["h"] - s04.thiem(r, full["drawdown"]))) < 1e-3 * full["drawdown"]
    s_exact = s04.Q_PROD * np.log(s04.R_OUT / s04.R_W) / (2 * np.pi * s04.K * s04.D)
    assert full["drawdown"] == pytest.approx(s_exact, rel=1e-2)
    assert abs(full["imbalance"]) < 1e-6
