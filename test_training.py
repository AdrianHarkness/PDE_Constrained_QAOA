"""Training: starting angles, the angle order Qiskit expects, cost scaling, and the optimizer. Run with: pytest"""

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


def ising_rms(problem):
    """sqrt(mean(J^2) + mean(h^2)) read off Qiskit's Ising operator."""
    operator = problem.to_ising()[0]
    size, coeffs = operator.paulis.z.sum(axis=1), operator.coeffs.real
    keep = np.abs(coeffs) > 1e-9 * np.abs(coeffs).max()
    return np.sqrt(sum(np.mean(coeffs[keep & (size == k)] ** 2) for k in (1, 2)))


@pytest.mark.parametrize("instance, penalty, xy", [("QUBO_4", 2.0164, 0.0379), ("QUBO_3", 0.0751, 0.0753)])
def test_cost_scale_is_the_typical_ising_coefficient(instance, penalty, xy):
    Phi, M, Kinv, yd = helpers.load_pde_data(str(benchmark.ROOT / "ifiss3.6" / f"{instance}_corrected.mat"))
    Q, q, c = helpers.generate_pde_qubo(M, Kinv, Phi, yd)
    lam = helpers.compute_lambda(Q, q, c, S)
    bqo = helpers.build_bqo(Q, q, c, S)
    bqo.remove_linear_constraint("hamming_weight")
    for problem, matrices, expected in (
        (helpers.build_penalty_qubo(Q, q, c, S, lam), helpers.build_penalty_matrices(Q, q, c, S, lam), penalty),
        (bqo, helpers.build_bqo_matrices(Q, q, c, S), xy),
    ):
        scale = helpers.cost_scale(*matrices[:2])
        assert scale == pytest.approx(expected, abs=5e-5)
        assert scale == pytest.approx(ising_rms(problem))


def test_cost_scale_without_a_cost():
    assert helpers.cost_scale(np.zeros((3, 3)), np.zeros(3)) == 1
    assert helpers.cost_scale(np.eye(3) / 3, -np.ones(3) / 3) == 1  # u^2 - u is always 0


def test_scale_cost_changes_only_the_size_of_the_cost():
    bits = np.array(list(np.ndindex(*[2] * (N + S))))
    f = lambda problem: np.array([problem.objective.evaluate(x) for x in bits])
    problem = helpers.build_bqo(Q, q, c, S, constraint_sense="<=")
    before = problem.prettyprint(), f(problem)
    scaled = helpers.scale_cost(problem)
    assert problem.prettyprint() == before[0]
    np.testing.assert_array_equal(f(problem), before[1])

    scale = helpers.cost_scale(*helpers.build_bqo_matrices(Q, q, c, S)[:2])
    np.testing.assert_allclose(f(scaled) * scale, before[1])  # same order, same optimum
    assert scaled.name == problem.name and scaled.objective.sense == problem.objective.sense
    assert [v.name for v in scaled.variables] == [v.name for v in problem.variables]
    limit, = scaled.linear_constraints
    assert (limit.name, limit.sense.label, limit.rhs, limit.linear.to_dict()) == ("hamming_weight", "<=", S, dict.fromkeys(range(N + S), 1))

    assert helpers.cost_scale(scaled.objective.quadratic.to_array(), scaled.objective.linear.to_array()) == pytest.approx(1)
    np.testing.assert_allclose(f(helpers.scale_cost(helpers.build_bqo(50 * Q, 50 * q, 50 * c, S))), f(scaled))


@pytest.mark.parametrize("case", [penalty_case, xy_case])
def test_scaled_problem_matches_benchmark_at_physical_angles(case):
    model, problem, circuits, index = case()
    ansatz = QAOAAnsatz(helpers.scale_cost(problem).to_ising()[0], DEPTH, **circuits)
    betas_first = helpers.qiskit_initial_point(DEPTH, np.random.default_rng(3))
    gammas, betas = helpers.initial_angles(DEPTH, np.random.default_rng(3))
    actual = Statevector(ansatz.assign_parameters(betas_first)).probabilities()[index]
    np.testing.assert_allclose(actual, model.probabilities(np.r_[gammas / model.scale, betas]), atol=1e-10)
    assert np.abs(actual - model.probabilities(np.r_[gammas, betas])).max() > 0.01


def test_benchmark_trains_on_the_scaled_cost(monkeypatch):
    class Optimizer:
        def minimize(self, fun, x0):
            self.start, self.value = x0, fun(x0)
            return type("Result", (), {"x": x0})

    optimizer = Optimizer()
    monkeypatch.setattr(helpers, "depth_sweep_optimizer", lambda: optimizer)
    model = xy_case()[0]
    monkeypatch.setitem(benchmark._problems, "I", (0, {"xy": model}))
    _, scores = benchmark._run(("I", "xy", DEPTH, 3))
    gammas, betas = helpers.initial_angles(DEPTH, np.random.default_rng(3))
    physical = np.r_[gammas / model.scale, betas]
    np.testing.assert_array_equal(optimizer.start, np.r_[gammas, betas])
    assert optimizer.value == pytest.approx(model.cvar(physical, 0.25) / model.scale)
    assert scores == pytest.approx(benchmark.score(model, model.probabilities(physical)))


def test_benchmark_trains_on_samples_like_the_depth_sweep(monkeypatch):
    class Optimizer:
        def minimize(self, fun, x0):
            self.values = np.array([fun(x0) for _ in range(20)])
            return type("Result", (), {"x": x0})

    optimizer = Optimizer()
    monkeypatch.setattr(helpers, "depth_sweep_optimizer", lambda: optimizer)
    model = xy_case()[0]
    monkeypatch.setitem(benchmark._problems, "I", (0, {"xy": model}))
    _, scores = benchmark._run(("I", "xy_sampled", DEPTH, 3))
    first = optimizer.values
    gammas, betas = helpers.initial_angles(DEPTH, np.random.default_rng(3))
    physical = np.r_[gammas / model.scale, betas]
    assert len(set(first)) == 20  # fresh samples at every evaluation
    assert abs(first.mean() - model.cvar(physical, 0.25) / model.scale) < 4 * first.std() / np.sqrt(20)
    assert scores == pytest.approx(benchmark.score(model, model.probabilities(physical)))  # exact
    benchmark._run(("I", "xy_sampled", DEPTH, 3))
    np.testing.assert_array_equal(optimizer.values, first)


def test_depth_sweep_starts_from_the_ramp(monkeypatch):
    class Stop(Exception):
        pass

    def optimizer(fun, x0, **_):
        raise Stop(x0, fun(x0))

    monkeypatch.setattr(helpers, "depth_sweep_optimizer", lambda: optimizer)
    model, problem, _, _ = penalty_case()
    with pytest.raises(Stop) as stopped:
        helpers.run_depth_sweep(problem, [DEPTH], Q, q, c, S, seeds=[5])
    start, energy = stopped.value.args

    gammas, betas = helpers.initial_angles(DEPTH, np.random.default_rng(5))
    np.testing.assert_array_equal(start, np.r_[betas, gammas])
    # The energy QAOA measures there (10,000 shots) is the exact one of the scaled model,
    # which the other order or the original cost would miss.
    energy_at = lambda g, b, scale: (model.cvar(np.r_[g / scale, b], 0.25) - problem.to_ising()[1]) / scale
    exact = energy_at(gammas, betas, model.scale)
    for wrong in (energy_at(betas, gammas, model.scale), energy_at(gammas, betas, 1)):
        assert abs(energy - exact) < 0.1 * abs(wrong - exact)


def test_depth_sweep_accepts_a_constraint(monkeypatch):
    monkeypatch.setattr(helpers, "depth_sweep_optimizer", lambda: helpers.COBYLA(maxiter=4))
    problem = helpers.build_bqo(Q, q, c, S, constraint_sense="<=")
    result = helpers.run_depth_sweep(problem, [1], Q, q, c, S, seeds=[0])
    assert np.isfinite(result["ar"]).all() and 0 < result["feasibility"] <= 1
    assert problem.get_num_linear_constraints() == 1


def test_depth_sweep_is_reproducible(monkeypatch):
    monkeypatch.setattr(helpers, "depth_sweep_optimizer", lambda: helpers.COBYLA(maxiter=4))
    problem = penalty_case()[1]
    sweep = lambda depths, seeds: np.array(list(helpers.run_depth_sweep(problem, depths, Q, q, c, S, seeds=seeds).values()))
    np.random.seed(0)
    first = sweep([1, 2], range(3))
    np.random.seed(1)
    assert first.shape == (4, 2, 3)  # metric, depth, seed
    np.testing.assert_array_equal(sweep([1, 2], range(3)), first)
    np.testing.assert_array_equal(sweep([2], [1]), first[:, 1:, 1:2])  # a run does not depend on the others
    assert all(len(set(row)) == 3 for row in first.reshape(-1, 3))


def test_every_sampler_call_has_its_own_seed(monkeypatch):
    used = []
    run = helpers.AerSimulator.run

    def record(self, *args, **kwargs):
        used.append(kwargs["seed_simulator"])
        return run(self, *args, **kwargs)

    monkeypatch.setattr(helpers.AerSimulator, "run", record)
    monkeypatch.setattr(helpers, "depth_sweep_optimizer", lambda: helpers.COBYLA(maxiter=6))
    sweep = lambda: helpers.run_depth_sweep(penalty_case()[1], [1, 2], Q, q, c, S, seeds=range(2))
    sweep()
    first = used.copy()
    used.clear()
    sweep()
    assert used == first
    assert len(set(first)) == len(first) == 2 * 2 * (6 + 1)  # 6 evaluations and the final sampling


def test_depth_sweep_plot():
    depths = [1, 2, 4]
    ar = np.array([[0.2, 0.9, 0.3], [0.5, 0.4, 0.6], [1.0, 0.7, 0.8]])
    fig = helpers.plot_depth_sweep(depths, ar, ar / 2)
    for ax, values in zip(fig.axes, (ar, ar / 2)):
        line, = ax.lines
        np.testing.assert_allclose(line.get_xydata(), np.c_[depths, np.median(values, axis=1)])
        band = ax.collections[0].get_paths()[0].vertices
        for p, row in zip(depths, values):
            y = band[band[:, 0] == p, 1]
            assert (y.min(), y.max()) == (row.min(), row.max())
        assert [text.get_text() for text in ax.texts] == [f"{v:.3f}" for v in np.median(values, axis=1)]
        assert "median and range of 3 seeds" in ax.get_title()
    guess = {"ar": 0.8, "feasibility": 0.1, "normalized_ar": 0.7, "p_optimal": 0.2}
    fig = helpers.plot_depth_sweep(depths, ar, ar / 2, guess=guess)
    assert [ax.lines[1].get_ydata()[0] for ax in fig.axes] == [0.8, 0.1]
    fig = helpers.plot_depth_comparison(depths, {"A": (dict.fromkeys(guess, ar), "C0")}, guess)
    assert [ax.lines[-1].get_ydata()[0] for ax in fig.axes] == [0.7, 0.1, 0.2]
    missing = ar.copy()
    missing[1, 0] = np.nan  # one run without feasible samples
    helpers.plot_depth_sweep(depths, missing, ar)
    single = helpers.plot_depth_sweep(depths, ar[:, 0], ar[:, 0])
    np.testing.assert_allclose(single.axes[0].lines[0].get_ydata(), ar[:, 0])
    helpers.plt.close("all")


def test_optimizer_stays_near_the_start():
    points = []

    def rosenbrock(x):  # slow to minimize, so the evaluation limit matters
        points.append(np.copy(x))
        return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)

    x0 = helpers.qiskit_initial_point(DEPTH, NoJitter)
    helpers.training_optimizer().minimize(rosenbrock, x0)
    first = np.abs(np.array(points[: len(x0) + 1]) - x0)
    np.testing.assert_array_equal(points[0], x0)
    assert first.max() == pytest.approx(0.1)  # COBYLA's own default is 1
    assert len(points) == 250


def noisy(points, seed=0):
    """A bowl with its minimum at 1, measured with noise. Appends every point it is asked for to *points*."""
    rng = np.random.default_rng(seed)

    def cost(x):
        points.append(np.copy(x))
        return np.sum((x - 1) ** 2) + rng.normal(scale=0.05)

    return cost


def test_restarted_optimizer(monkeypatch):
    runs = []  # start, evaluations allowed, result of every COBYLA run
    minimize = helpers.COBYLA.minimize

    def record(self, fun, x0, *args):
        result = minimize(self, fun, x0, *args)
        runs.append((np.copy(x0), self.settings["maxiter"], np.copy(result.x), result.nfev))
        return result

    monkeypatch.setattr(helpers.COBYLA, "minimize", record)
    points, x0 = [], np.zeros(6)
    optimizer = helpers.depth_sweep_optimizer()
    result = optimizer.minimize(noisy(points), x0)

    assert 250 - (len(x0) + 2) < len(points) <= 250 and result.nfev == len(points)
    assert len(runs) > 2 and runs[0][3] < 100  # the first run stopped early
    np.testing.assert_array_equal(runs[0][0], x0)
    used = 0
    for (_, _, end, evaluations), (start, allowed, _, _) in zip(runs, runs[1:]):
        used += evaluations
        np.testing.assert_array_equal(start, end)  # goes on from the last result
        assert allowed == 250 - used
        assert np.abs(points[used + 1] - start).max() == pytest.approx(0.4)  # with a large step again
    np.testing.assert_array_equal(result.x, runs[-1][2])

    again = []
    np.testing.assert_array_equal(optimizer.minimize(noisy(again), x0).x, result.x)  # nothing left over
    np.testing.assert_array_equal(again, points)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n, maxiter", [(2, 4), (2, 30), (6, 41), (10, 100)])
def test_restarted_optimizer_keeps_to_the_limit(n, maxiter, seed):
    points = []
    helpers.RestartedCOBYLA(rhobeg=0.4, tol=0.04, maxiter=maxiter).minimize(noisy(points, seed), np.zeros(n))
    assert maxiter - (n + 2) < len(points) <= maxiter


def test_which_optimizer_trains_what(monkeypatch):
    single = helpers.training_optimizer()
    assert type(single) is helpers.COBYLA
    assert (single.settings["rhobeg"], single.settings["maxiter"]) == (0.1, 250)

    used = []
    minimize = helpers.RestartedCOBYLA.minimize
    monkeypatch.setattr(helpers.RestartedCOBYLA, "minimize", lambda self, *args, **kwargs: used.append(self) or minimize(self, *args, **kwargs))
    helpers.run_depth_sweep(penalty_case()[1], [1], Q, q, c, S, seeds=[0, 1])
    assert len(used) == 2
