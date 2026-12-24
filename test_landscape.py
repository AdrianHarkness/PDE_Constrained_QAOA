"""Depth-1 landscapes agree with the real circuits and with the benchmark. Run with: pytest"""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import Statevector

import benchmark
import pde_qaoa_helpers as helpers

N, S, LAM = 4, 2, 0.7
rng = np.random.default_rng(0)
A = rng.normal(size=(N, N))
Q, q, c = A @ A.T / 4, rng.normal(size=N), 1.3
GAMMAS, BETAS = rng.uniform(0, 8, 4), rng.uniform(-np.pi / 2, np.pi / 2, 7)


def penalty():
    return helpers.penalty_landscape(Q, q, c, S, LAM), helpers.build_penalty_qubo(Q, q, c, S, LAM), {}


def xy():
    problem = helpers.build_bqo(Q, q, c, S)
    problem.remove_linear_constraint("hamming_weight")
    n = problem.get_num_vars()
    circuits = dict(initial_state=helpers.prepare_dicke_state(n, S), mixer_operator=helpers.build_ring_xy_mixer(n))
    return helpers.xy_landscape(Q, q, c, S), problem, circuits


@pytest.mark.parametrize("case", [penalty, xy])
def test_maps_match_the_qiskit_circuits(case):
    evaluate, problem, circuits = case()
    ansatz = QAOAAnsatz(helpers.scale_cost(problem).to_ising()[0], 1, **circuits)
    bits = (np.arange(2**ansatz.num_qubits)[:, None] >> np.arange(ansatz.num_qubits)) & 1
    cost = np.array([problem.objective.evaluate(x) for x in bits])
    choices, f = helpers.feasible_choices(Q, q, c, S)
    optimal = (bits[:, :N] == choices[f.argmin()]).all(axis=1)
    for betas in (BETAS, BETAS[:2]):  # more than five values of beta are combined from five
        maps = evaluate(GAMMAS, betas)
        for i, beta in enumerate(betas):
            for j, gamma in enumerate(GAMMAS):
                p = Statevector(ansatz.assign_parameters([beta, gamma])).probabilities()  # betas first
                assert maps["cost"][i, j] == pytest.approx(p @ cost)
                assert maps["p_optimal"][i, j] == pytest.approx(p[optimal].sum(), abs=1e-12)


@pytest.mark.parametrize("case, ones", [(penalty, None), (xy, S)])
def test_angles_of_zero_give_the_start_state(case, ones):
    evaluate, problem, _ = case()
    assert evaluate(0, 0)["cost"].item() == pytest.approx(helpers.guessing_cost(problem, ones=ones))


def test_xy_map_depends_on_gamma():
    # It would not if the circuit started from a single bitstring
    assert np.ptp(xy()[0](GAMMAS, [-0.3])["cost"]) > 0.01


def test_main_problem_matches_the_benchmark():
    Phi, M, Kinv, yd = helpers.load_pde_data(str(benchmark.ROOT / "ifiss3.6/QUBO_4_corrected.mat"))
    Q, q, c = helpers.generate_pde_qubo(M, Kinv, Phi, yd)
    lam = helpers.compute_lambda(Q, q, c, S)
    for evaluate, model in (
        (helpers.penalty_landscape(Q, q, c, S, lam),
         benchmark.PenaltyModel(*helpers.build_penalty_matrices(Q, q, c, S, lam)[:3], Q, q, c)),
        (helpers.xy_landscape(Q, q, c, S), benchmark.XYModel(*helpers.build_bqo_matrices(Q, q, c, S)[:3], Q, q, S)),
    ):
        maps = evaluate(GAMMAS[:2], BETAS)
        for i, j in ((0, 0), (3, 1), (6, 0)):
            p = model.probabilities(np.array([GAMMAS[j] / model.scale, BETAS[i]]))
            assert maps["cost"][i, j] == pytest.approx(p @ model.cost)
            assert maps["p_optimal"][i, j] == pytest.approx(benchmark.score(model, p)["p_optimal"], abs=1e-12)


@pytest.mark.parametrize("case", [penalty, xy])
def test_marked_points_and_figure(case):
    evaluate, _, _ = case()
    gammas, betas = np.linspace(0, 3, 13), np.linspace(-1.5, 1.5, 11)
    maps = evaluate(gammas, betas)
    points = helpers.landscape_points(evaluate, gammas, betas, maps)
    at = {name: {key: value.item() for key, value in evaluate(*point).items()} for name, point in points.items()}
    start, end, lowest, likeliest = at.values()

    low, high = (np.concatenate(helpers.initial_angles(1, Ends(k))) for k in (0, 1))
    np.testing.assert_allclose(points["Start of training"], (low + high) / 2)
    assert end["cost"] < start["cost"]
    assert lowest["cost"] == pytest.approx(maps["cost"].min())
    assert likeliest["p_optimal"] == pytest.approx(maps["p_optimal"].max())

    models = {"A": {"maps": maps, "points": points, "guess": {"cost": 1.0, "p_optimal": 0.1}}}
    fig = helpers.plot_landscapes(gammas, betas, models)
    for ax in fig.axes[:2]:
        assert [tuple(np.ravel(line.get_data())) for line in ax.lines] == list(points.values())
    helpers.plt.close("all")


class Ends:
    """Random generator that always draws the lowest (0) or highest (1) value."""

    def __init__(self, end):
        self.end = end

    def uniform(self, low, high, size):
        return np.full(size, (low, high)[self.end])
