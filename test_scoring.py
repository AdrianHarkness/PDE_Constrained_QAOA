"""Samples are scored with the original objective f(u), never with the penalty. Run with: pytest"""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit_optimization.optimizers import SPSA

import pde_qaoa_helpers as helpers

# Small problem with the structure of the PDE one: 4 sources, at most 3 on.
# The target is chosen so that switching on all 4 (infeasible) beats every feasible choice.
N, S, LAM = 4, 3, 0.5
rng = np.random.default_rng(0)
A, B = rng.uniform(size=(2, 6, 6))
M, KINV = A @ A.T / 6 + np.eye(6), B @ B.T / 6
PHI = rng.uniform(size=(6, N))
STATES = KINV @ M @ PHI
YD = 1.1 * STATES.sum(axis=1)
Q, q, c = helpers.generate_pde_qubo(M, KINV, PHI, YD)


def direct(u):
    misfit = STATES @ u - YD
    return 0.5 * misfit @ M @ misfit


CHOICES = [np.array(u, dtype=float) for u in product((0, 1), repeat=N)]
OPTIMUM = min(direct(u) for u in CHOICES if u.sum() <= S)
ALL_ON = np.ones(N)


def all_samples(n_extra):
    """Every bitstring on N + n_extra bits, equally likely."""
    bits = list(product((0.0, 1.0), repeat=N + n_extra))
    return [SimpleNamespace(x=np.array(b), fval=np.nan, probability=1 / len(bits)) for b in bits]


def test_slack_bits_do_not_change_the_score():
    u = [1.0, 0.0, 1.0, 0.0]
    right, wrong = (SimpleNamespace(x=np.array(u + v), probability=0.5) for v in ([1.0, 0.0], [1.0, 1.0]))
    penalized = helpers.build_penalty_qubo(Q, q, c, S, LAM).objective
    assert penalized.evaluate(right.x) == pytest.approx(direct(np.array(u)))
    assert penalized.evaluate(wrong.x) == pytest.approx(direct(np.array(u)) + 4 * LAM)

    helpers.process_samples([right, wrong], Q, q, c)
    assert right.fval == wrong.fval == pytest.approx(direct(np.array(u)), rel=1e-10)


@pytest.mark.parametrize("n_extra", [2, S], ids=["penalty", "xy"])
def test_process_samples(n_extra):
    samples = helpers.process_samples(all_samples(n_extra), Q, q, c)
    assert all(len(samp.x) == N for samp in samples)
    np.testing.assert_allclose([samp.fval for samp in samples], [direct(samp.x) for samp in samples], rtol=1e-10)

    ratios = [OPTIMUM / samp.fval for samp in helpers.filter_feasible(samples, S)]
    assert max(ratios) == pytest.approx(1, abs=1e-10)
    expected_ar, feasibility = helpers.compute_conditional_expected_ar(samples, OPTIMUM, S)
    assert expected_ar == pytest.approx(np.mean([OPTIMUM / direct(u) for u in CHOICES if u.sum() <= S]))
    assert feasibility == pytest.approx(15 / 16)


def test_infeasible_sample_is_not_reported_as_best():
    assert direct(ALL_ON) < OPTIMUM
    samples = helpers.process_samples(all_samples(2), Q, q, c)
    assert samples[0].x.sum() > S  # lowest f of all samples, but not allowed
    best = helpers.best_feasible_sample(samples, S)
    assert best.x.sum() <= S
    assert best.fval == pytest.approx(OPTIMUM)
    assert helpers.best_feasible_sample(samples[:1], S) is None


def test_depth_sweep_scores_without_penalty(monkeypatch):
    monkeypatch.setattr(helpers, "SPSA", lambda: SPSA(maxiter=2, learning_rate=0.1, perturbation=0.1))
    np.random.seed(0)

    ars, feasibilities = helpers.run_depth_sweep(
        helpers.build_penalty_qubo(Q, q, c, S, LAM), [1], OPTIMUM, Q, q, c, S)
    assert 0 < ars[0] <= 1 and 0 < feasibilities[0] <= 1

    # If every choice of sources has the same f, every feasible sample is optimal.
    flat = np.zeros((N, N)), np.zeros(N), 1.0
    ars, feasibilities = helpers.run_depth_sweep(
        helpers.build_penalty_qubo(*flat, S, LAM), [1], 1.0, *flat, S)
    assert ars[0] == pytest.approx(1)
    assert 0 < feasibilities[0] <= 1
