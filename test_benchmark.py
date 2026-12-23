"""Check the benchmark's exact simulation against Qiskit circuits built by the repo helpers."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import Statevector

import benchmark
import pde_qaoa_helpers as helpers

N, S, DEPTH = 5, 2, 2
rng = np.random.default_rng(1)
A = rng.normal(size=(N, N))
Q, q, c = A @ A.T / 4, rng.normal(size=N), 1.3
GAMMAS, BETAS = rng.uniform(0, 2 * np.pi, (2, DEPTH))


def qiskit_probabilities(problem, initial_state=None, mixer=None):
    operator, _ = problem.to_ising()
    ansatz = QAOAAnsatz(operator, DEPTH, initial_state=initial_state, mixer_operator=mixer)
    values = {**{f"γ[{i}]": g for i, g in enumerate(GAMMAS)}, **{f"β[{i}]": b for i, b in enumerate(BETAS)}}
    assert {p.name for p in ansatz.parameters} == set(values)
    return Statevector(ansatz.assign_parameters({p: values[p.name] for p in ansatz.parameters})).probabilities()


def test_penalty_model_matches_qiskit():
    lam = 0.7
    Q_total, q_total, c_total, _ = helpers.build_penalty_matrices(Q, q, c, S, lam)
    model = benchmark.PenaltyModel(Q_total, q_total, c_total, Q, q, c)
    expected = qiskit_probabilities(helpers.build_penalty_qubo(Q, q, c, S, lam))
    np.testing.assert_allclose(model.probabilities(np.r_[GAMMAS, BETAS]), expected, atol=1e-10)


def test_xy_model_matches_qiskit():
    padded_Q, padded_q, c_xy, total = helpers.build_bqo_matrices(Q, q, c, S)
    model = benchmark.XYModel(padded_Q, padded_q, c_xy, Q, q, S)
    problem = helpers.build_bqo(Q, q, c, S)
    problem.remove_linear_constraint("hamming_weight")
    start = QuantumCircuit(total)
    amplitudes = np.zeros(2**total)
    index = [sum(1 << k for k in on) for on in model.states]
    amplitudes[index] = len(index) ** -0.5
    start.prepare_state(amplitudes)
    reset_free = Statevector.from_instruction(start)
    helper_state = helpers.prepare_dicke_state(total, S).data[0].operation.params
    np.testing.assert_allclose(np.real(helper_state), np.real(reset_free.data), atol=1e-10)

    expected = qiskit_probabilities(problem, start, helpers.build_ring_xy_mixer(total))
    np.testing.assert_allclose(model.probabilities(np.r_[GAMMAS, BETAS]), expected[index], atol=1e-10)
    assert expected[index].sum() == pytest.approx(1)


def test_cvar():
    model = benchmark.Model()
    model.cost = np.array([3.0, 1.0, 2.0])
    model.order = np.argsort(model.cost)
    model.probabilities = lambda _: np.array([0.5, 0.1, 0.4])
    assert model.cvar(None, 1) == pytest.approx(0.1 * 1 + 0.4 * 2 + 0.5 * 3)
    assert model.cvar(None, 0.25) == pytest.approx((0.1 * 1 + 0.15 * 2) / 0.25)


def test_frontier_keeps_only_unbeaten_points():
    assert benchmark.frontier([(1, 5), (2, 4), (2, 3), (0, 5), (3, 1), (2.5, 1)]) == [(1, 5), (2, 4), (3, 1)]
    assert benchmark.frontier([(1, 1), (1, 1)]) == [(1, 1)]


def test_circuit_cost_matches_full_circuit():
    """Start state + depth x one layer, as logged, equals compiling the whole XY circuit."""
    path = benchmark.ROOT / "ifiss3.6" / "QUBO_3_corrected.mat"
    start, layer = benchmark.cost_circuits(helpers, path)["xy"]
    small_start = QuantumCircuit(layer.num_qubits)
    small_start.x([0, 1])
    whole = small_start.compose(layer).compose(layer)
    assert benchmark.count_cnots(whole) == benchmark.count_cnots(small_start) + 2 * benchmark.count_cnots(layer)
    assert benchmark.count_cnots(None) == 0
    assert benchmark.count_cnots(start) > 0


def test_fix_effect_wording():
    def rows(stage, share, cnots):
        guess = dict(stage=stage, instance="I", depth=0, seed=0, feasibility=0.1, p_optimal=0.1, cnots="")
        return [dict(guess, method="random"), dict(guess, method="random_feasible")] + [
            dict(guess, method="xy", depth=3, seed=k, feasibility=share[k], cnots=cnots) for k in range(2)]

    log = rows("a", [0.2, 0.3], 100) + rows("b", [0.4, 0.5], 40) + rows("c", [0.5, 0.4], 40)
    effect = lambda before, after, metric: benchmark.effect(log, before, after, "I", "xy", 3, metric)
    assert effect("a", "b", "feasibility") == ("better +20 pts", "better")
    assert effect("b", "a", "feasibility") == ("worse −20 pts", "worse")
    assert effect("b", "c", "feasibility")[1] == ""
    assert effect("a", "b", "cnots") == ("better −60", "better")
    assert effect("b", "c", "cnots") == ("no change", "")
