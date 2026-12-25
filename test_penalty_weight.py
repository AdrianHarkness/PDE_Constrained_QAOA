"""The tight penalty weight follows the paper's rounding rule. Run with: pytest"""

from pathlib import Path

import numpy as np
import pytest

from pde_qaoa_helpers import build_penalty_matrices, compute_lambda, generate_pde_qubo, load_pde_data, precompute_costs

DATA_DIR = Path(__file__).resolve().parent / "ifiss3.6"


def separable(target):
    """Q, q, c of |u - target|^2. Its minimizer over the box is target, clipped to [0, 1]."""
    target = np.array(target)
    return np.eye(len(target)), -2 * target, target @ target


def test_rounds_the_largest_entries():
    # Relaxed minimum 0 at the target; rounded to (0, 1, 1)
    assert compute_lambda(*separable([0.2, 0.7, 0.6]), s=2) == pytest.approx(0.2**2 + 0.3**2 + 0.4**2)


def test_zero_entries_stay_off():
    # Only one entry is nonzero, so only that one is switched on although s = 2
    assert compute_lambda(*separable([-0.5, 0.7, 0.0]), s=2) == pytest.approx(0.3**2)


def test_first_of_equal_entries_and_no_effect_of_rounding_errors():
    Q, q, c = separable([1.5, 1.2, 1.1])  # all three reach 1; the exact solution is a tie
    expected = 1.1**2 - 0.1**2  # what leaving out the last one costs
    assert compute_lambda(Q, q, c, s=2) == pytest.approx(expected)
    rng = np.random.default_rng(0)
    for _ in range(20):
        noise = rng.normal(size=Q.shape) * 1e-15
        assert compute_lambda(Q + noise + noise.T, q, c, s=2) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("name, on", [("QUBO_4", [1, 3]), ("QUBO_3", [4])])
def test_problem_instances(name, on):
    Phi, M, Kinv, yd = load_pde_data(DATA_DIR / f"{name}_corrected.mat")
    Q, q, c = generate_pde_qubo(M, Kinv, Phi, yd)
    lam = compute_lambda(Q, q, c, 2)
    u = np.zeros(len(q))
    u[on] = 1
    relaxed_minimum = u @ Q @ u + q @ u + c - lam
    assert relaxed_minimum == pytest.approx({"QUBO_4": 0.104498, "QUBO_3": 0.472378}[name], abs=1e-6)

    costs = precompute_costs(*build_penalty_matrices(Q, q, c, 2, lam))
    best = [int(b) for b in f"{costs.argmin():b}".zfill(len(q) + 2)[::-1]][: len(q)]
    assert sum(best) <= 2  # the penalty is large enough
