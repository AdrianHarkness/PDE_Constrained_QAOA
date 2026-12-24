"""Checks on the PDE data files and the QUBO built from them. Run with: pytest"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from build_qubo_data import save_or_compare
from pde_qaoa_helpers import generate_pde_qubo, load_pde_data

DATA_DIR = Path(__file__).resolve().parent / "ifiss3.6"
INSTANCES = ["QUBO_3", "QUBO_4"]

SIDE = 17
H = 2 / (SIDE - 1)
GRID = np.linspace(-1, 1, SIDE)
X, Y = np.tile(GRID, SIDE), np.repeat(GRID, SIDE)
INTERIOR = (abs(X) < 1) & (abs(Y) < 1)


def assemble_q1():
    """Mass and stiffness matrices by element-by-element Q1 assembly."""
    # Local node order: (0,0), (1,0), (0,1), (1,1); the stiffness is independent of h in 2D.
    mass = H**2 / 36 * np.array([[4, 2, 2, 1], [2, 4, 1, 2], [2, 1, 4, 2], [1, 2, 2, 4]])
    stiff = np.array([[4, -1, -1, -2], [-1, 4, -2, -1], [-1, -2, 4, -1], [-2, -1, -1, 4]]) / 6
    M, K = np.zeros((SIDE**2, SIDE**2)), np.zeros((SIDE**2, SIDE**2))
    for row in range(SIDE - 1):
        for col in range(SIDE - 1):
            i = row * SIDE + col
            nodes = np.ix_([i, i + 1, i + SIDE, i + SIDE + 1], [i, i + 1, i + SIDE, i + SIDE + 1])
            M[nodes] += mass
            K[nodes] += stiff
    return M, K


@pytest.fixture(params=INSTANCES)
def name(request):
    return request.param


@pytest.fixture
def data(name):
    return load_pde_data(DATA_DIR / f"{name}_corrected.mat")


def test_states_vanish_on_boundary(data):
    Phi, M, Kinv, _ = data
    states = Kinv @ M @ Phi
    assert np.all(states[~INTERIOR] == 0)
    assert states[INTERIOR].min() > 0


def test_loader_rejects_old_format(name):
    with pytest.raises(ValueError, match="_corrected.mat"):
        load_pde_data(DATA_DIR / f"{name}.mat")


def test_sources_and_target_unchanged(name, data):
    old = scipy.io.loadmat(DATA_DIR / f"{name}.mat")
    np.testing.assert_array_equal(data[0], old["Phi"])
    np.testing.assert_array_equal(data[3], old["yhat_vec"].squeeze())


@pytest.mark.parametrize("instance, n_sources", [("QUBO_3", 12), ("QUBO_4", 16)])
def test_saved_positions_rebuild_sources(instance, n_sources):
    x, y = np.loadtxt(DATA_DIR / f"{instance}_sources.csv", delimiter=",", skiprows=1, unpack=True)
    assert len(x) == n_sources
    assert min(x.min(), y.min()) >= 0.1 and max(x.max(), y.max()) <= 0.9
    Phi = load_pde_data(DATA_DIR / f"{instance}_corrected.mat")[0]
    rebuilt = np.exp(-((X[:, None] - x) ** 2) - (Y[:, None] - y) ** 2)
    np.testing.assert_allclose(rebuilt, Phi, rtol=0, atol=1e-14)


def test_build_script_reproduces_the_data(name, data, tmp_path, capsys):
    path = tmp_path / f"{name}_corrected.mat"
    save_or_compare(name, path)
    for new, old in zip(load_pde_data(path), data, strict=True):
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-13)

    written = path.read_bytes()
    save_or_compare(name, path)
    assert "left unchanged" in capsys.readouterr().out
    assert path.read_bytes() == written


def test_qubo_matches_direct_evaluation(data):
    Phi, M_file, Kinv, yd = data
    Q, q, c = generate_pde_qubo(M_file, Kinv, Phi, yd)
    np.testing.assert_allclose(Q, Q.T, rtol=0, atol=1e-14)

    M, K = assemble_q1()
    np.testing.assert_allclose(M_file, M, rtol=0, atol=1e-15)
    rng = np.random.default_rng(0)
    for u in rng.integers(0, 2, size=(10, Phi.shape[1])):
        y = np.zeros(SIDE**2)
        y[INTERIOR] = np.linalg.solve(K[np.ix_(INTERIOR, INTERIOR)], (M @ Phi @ u)[INTERIOR])
        direct = 0.5 * (y - yd) @ M @ (y - yd)
        assert u @ Q @ u + q @ u + c == pytest.approx(direct, rel=1e-10)


@pytest.mark.parametrize(
    "instance, best_set, best_value, all_off",
    [("QUBO_3", (4,), 0.4734, 0.4749), ("QUBO_4", (0, 14), 0.2667, 0.5504)],
)
def test_optimum_with_at_most_two_sources(instance, best_set, best_value, all_off):
    Phi, M, Kinv, yd = load_pde_data(DATA_DIR / f"{instance}_corrected.mat")
    Q, q, c = generate_pde_qubo(M, Kinv, Phi, yd)
    values = {
        on: Q[np.ix_(on, on)].sum() + q[list(on)].sum() + c
        for r in range(3)
        for on in combinations(range(len(q)), r)
    }
    assert min(values, key=values.get) == best_set
    assert values[best_set] == pytest.approx(best_value, abs=5e-5)
    assert values[()] == pytest.approx(all_off, abs=5e-5)
