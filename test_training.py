"""Starting angles for training: the ramp itself, and the angle order Qiskit expects. Run with: pytest"""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import Statevector

import benchmark
import pde_qaoa_helpers as helpers

N, S, DEPTH = 4, 2, 3
rng = np.random.default_rng(0)
A = rng.normal(size=(N, N))
Q, q, c = A @ A.T / 4, rng.normal(size=N), 1.3


class NoJitter:
    uniform = staticmethod(lambda low, high, size: np.ones(size))


def test_ramp():
    gammas, betas = helpers.initial_angles(5, NoJitter)
    np.testing.assert_allclose(gammas, [0.1, 0.3, 0.5, 0.7, 0.9])
    np.testing.assert_allclose(betas, [-0.54, -0.42, -0.3, -0.18, -0.06])


def test_jitter():
    ramp = np.concatenate(helpers.initial_angles(5, NoJitter))
    points = np.array([np.concatenate(helpers.initial_angles(5, np.random.default_rng(seed))) for seed in range(50)])
    ratios = points / ramp
    assert ratios.min() >= 0.8 and ratios.max() <= 1.2
    assert (np.ptp(ratios, axis=0) > 0.3).all() and (np.ptp(ratios, axis=1) > 0.05).all()  # every angle on its own
    np.testing.assert_array_equal(points[7], np.concatenate(helpers.initial_angles(5, np.random.default_rng(7))))


def penalty_case():
    matrices = helpers.build_penalty_matrices(Q, q, c, S, 0.7)[:3]
    problem = helpers.build_penalty_qubo(Q, q, c, S, 0.7)
    return benchmark.PenaltyModel(*matrices, Q, q, c), problem, {}, slice(None)


def xy_case():
    padded_Q, padded_q, c_xy, total = helpers.build_bqo_matrices(Q, q, c, S)
    model = benchmark.XYModel(padded_Q, padded_q, c_xy, Q, q, S)
    problem = helpers.build_bqo(Q, q, c, S)
    problem.remove_linear_constraint("hamming_weight")
    circuits = dict(initial_state=helpers.prepare_dicke_state(total, S), mixer_operator=helpers.build_ring_xy_mixer(total))
    return model, problem, circuits, [sum(1 << k for k in on) for on in model.states]


@pytest.mark.parametrize("case", [penalty_case, xy_case])
def test_qiskit_and_benchmark_start_from_the_same_state(case):
    model, problem, circuits, index = case()
    ansatz = QAOAAnsatz(problem.to_ising()[0], DEPTH, **circuits)
    # Angles are assigned by position, as QAOA does with initial_point.
    qiskit = lambda point: Statevector(ansatz.assign_parameters(point)).probabilities()[index]

    gammas_first = benchmark.initial_point(DEPTH, np.random.default_rng(3))
    betas_first = helpers.qiskit_initial_point(DEPTH, np.random.default_rng(3))
    expected = model.probabilities(gammas_first)
    np.testing.assert_allclose(qiskit(betas_first), expected, atol=1e-10)
    assert np.abs(qiskit(gammas_first) - expected).max() > 0.01

    flipped = betas_first * np.repeat([-1, 1], DEPTH)  # the sign of beta matters
    assert np.abs(qiskit(flipped) - expected).max() > 0.01
    # The ramp already helps before training; with the wrong sign of beta it hurts.
    uniform = model.cost.mean()
    assert expected @ model.cost < uniform < qiskit(flipped) @ model.cost


def test_depth_sweep_starts_from_the_ramp(monkeypatch):
    class Stop(Exception):
        pass

    def optimizer(fun, x0, **_):
        raise Stop(x0, fun(x0))

    monkeypatch.setattr(helpers, "SPSA", lambda: optimizer)
    np.random.seed(5)
    model, problem, _, _ = penalty_case()
    with pytest.raises(Stop) as stopped:
        helpers.run_depth_sweep(problem, [DEPTH], 1.0, Q, q, c, S)
    start, energy = stopped.value.args

    gammas, betas = helpers.initial_angles(DEPTH, np.random.RandomState(5))
    np.testing.assert_array_equal(start, np.r_[betas, gammas])
    # The energy QAOA measures there (10,000 shots) is the exact one, which the other order would miss.
    exact, swapped = (model.cvar(np.r_[pair], 0.25) - problem.to_ising()[1] for pair in ((gammas, betas), (betas, gammas)))
    assert abs(energy - exact) < 0.1 * abs(swapped - exact)
