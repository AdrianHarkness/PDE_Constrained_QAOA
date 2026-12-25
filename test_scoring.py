"""Samples are scored with the original objective f(u), never with the penalty. Run with: pytest"""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit_optimization.optimizers import COBYLA

import benchmark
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
    # Every bitstring equally likely is what random guessing means
    metrics = helpers.score_samples(samples, Q, q, c, S)
    feasible = np.array([direct(u) for u in CHOICES if u.sum() <= S])
    assert metrics == pytest.approx({
        "feasibility": 15 / 16,
        "ar": np.mean(OPTIMUM / feasible),
        "normalized_ar": np.mean((feasible.max() - feasible) / (feasible.max() - OPTIMUM)),
        "p_optimal": 1 / 16,
    })
    assert helpers.guessing_baseline(Q, q, c, S) == pytest.approx(metrics | {"p_optimal": 1 / 15})


def test_infeasible_sample_is_not_reported_as_best():
    assert direct(ALL_ON) < OPTIMUM
    samples = helpers.process_samples(all_samples(2), Q, q, c)
    assert samples[0].x.sum() > S  # lowest f of all samples, but not allowed
    best = helpers.best_feasible_sample(samples, S)
    assert best.x.sum() <= S
    assert best.fval == pytest.approx(OPTIMUM)
    assert helpers.best_feasible_sample(samples[:1], S) is None


def test_no_feasible_samples(capsys):
    samples = [SimpleNamespace(x=ALL_ON, fval=direct(ALL_ON), probability=1.0)]
    metrics = helpers.score_samples(samples, Q, q, c, S)
    assert metrics["feasibility"] == metrics["p_optimal"] == 0
    assert np.isnan(metrics["ar"]) and np.isnan(metrics["normalized_ar"])
    helpers.print_results({"run": metrics})
    assert capsys.readouterr().out.count("no feasible samples") == 2


def test_metrics_match_the_benchmark():
    model = benchmark.PenaltyModel(*helpers.build_penalty_matrices(Q, q, c, 2, LAM)[:3], Q, q, c)
    p = np.random.default_rng(1).dirichlet(np.ones(len(model.f)))
    bits = (np.arange(len(p))[:, None] >> np.arange(model.n_qubits)) & 1
    samples = [SimpleNamespace(x=b.astype(float), probability=w) for b, w in zip(bits, p)]
    helpers.process_samples(samples, Q, q, c)
    expected = benchmark.score(model, p)
    assert helpers.score_samples(samples, Q, q, c, 2) == pytest.approx(
        {"feasibility": expected["feasibility"], "ar": expected["ar_objective"],
         "normalized_ar": expected["normalized_ar"], "p_optimal": expected["p_optimal"]})


def test_guessing_baseline_on_the_main_problem():
    Phi, M, Kinv, yd = helpers.load_pde_data(benchmark.ROOT / "ifiss3.6/QUBO_4_corrected.mat")
    guess = helpers.guessing_baseline(*helpers.generate_pde_qubo(M, Kinv, Phi, yd), 2)
    logged = {"feasibility": 0.00209045, "ar": 0.844584, "normalized_ar": 0.805118, "p_optimal": 0.00729927}
    assert guess == pytest.approx(logged, rel=1e-5)  # results/benchmark_log.csv


def test_guessing_cost_and_training_values():
    model = helpers.build_penalty_qubo(Q, q, c, S, LAM)
    bits = np.array(list(product((0, 1), repeat=model.get_num_vars())))
    f = np.array([model.objective.evaluate(x) for x in bits])
    assert helpers.guessing_cost(model) == pytest.approx(f.mean())
    assert helpers.guessing_cost(model, ones=2) == pytest.approx(f[bits.sum(axis=1) == 2].mean())

    operator, offset = helpers.scale_cost(model).to_ising()
    logged = [np.sum(np.real(np.diag(operator.to_matrix()))) / len(f) + 1 + 0j]  # mean energy, plus 1
    scale = helpers.cost_scale(model.objective.quadratic.to_array(), model.objective.linear.to_array())
    np.testing.assert_allclose(helpers.training_values_in_cost_units(logged, model), f.mean() + scale)


def test_merge_choices_adds_up_the_extra_bits():
    samples = [SimpleNamespace(x=np.array(x, dtype=float), probability=p, fval=np.nan)
               for x, p in (([1, 0, 1, 0, 0, 0], 0.3), ([0, 0, 0, 0, 1, 1], 0.4), ([1, 0, 1, 0, 1, 0], 0.3))]
    merged = helpers.merge_choices(helpers.process_samples(samples, Q, q, c))
    assert list(merged) == [(1, 0, 1, 0), (0, 0, 0, 0)]  # likeliest first
    assert [p for p, _ in merged.values()] == pytest.approx([0.6, 0.4])
    assert [helpers.source_label(u) for u in merged] == ["0, 2", "none"]


@pytest.mark.parametrize("noisy", ["mixed", "none feasible"])
def test_histograms_show_every_sample(noisy):
    samples = helpers.process_samples(all_samples(2), Q, q, c)
    infeasible = [SimpleNamespace(x=ALL_ON, fval=direct(ALL_ON), probability=1.0)]
    fig = helpers.plot_approx_ratio_and_hamming(
        samples, samples if noisy == "mixed" else infeasible, Q, q, c, S, color="#257de0")
    feasible_color = helpers.to_rgb("#257de0")
    for ax, feasibility in zip(fig.axes, [15 / 16] * 2 + [15 / 16 if noisy == "mixed" else 0] * 2):
        solid, faint = (sum(b.get_height() for b in ax.patches if (b.get_facecolor()[:3] == feasible_color) is kind)
                        for kind in (True, False))
        assert (solid, faint) == pytest.approx((feasibility, 1 - feasibility))
    solid = [b for b in fig.axes[0].patches if b.get_facecolor()[:3] == feasible_color and b.get_height() > 0]
    assert max(b.get_x() + b.get_width() for b in solid) <= 1  # the optimum is not drawn beyond 1
    helpers.plot_top_choices(samples, infeasible, Q, q, c, S, color="#257de0")
    helpers.plt.close("all")


@pytest.mark.parametrize("instance, n_best", [("QUBO_4", 2), ("QUBO_3", 1)])
def test_choices_figure_shows_the_right_ratios(instance, n_best):
    Phi, M, Kinv, yd = helpers.load_pde_data(benchmark.ROOT / f"ifiss3.6/{instance}_corrected.mat")
    problem = helpers.generate_pde_qubo(M, Kinv, Phi, yd)
    choices, f = helpers.feasible_choices(*problem, 2)
    assert choices[f.argmin()].sum() == n_best

    grid = helpers.plot_choices(Phi, yd, *problem, 2).axes[1]
    shown = np.ma.filled(grid.images[0].get_array().astype(float), np.nan)
    order = [int(label.get_text()) for label in grid.get_xticklabels()]
    assert np.isfinite(shown).sum() == len(f) - 1  # every feasible choice except all off
    for row, col in np.argwhere(np.isfinite(shown)):
        u = np.zeros(len(order))
        u[[order[row], order[col]]] = 1  # the diagonal is a single source
        assert shown[row, col] == pytest.approx(f.min() / helpers.original_objective(u, *problem))
    (x,), (y,) = grid.lines[0].get_data()  # the star
    assert {order[int(x)], order[int(y)]} == set(np.flatnonzero(choices[f.argmin()]))
    helpers.plt.close("all")


def test_depth_sweep_scores_without_penalty(monkeypatch):
    monkeypatch.setattr(helpers, "depth_sweep_optimizer", lambda: COBYLA(rhobeg=0.1, maxiter=5))

    result = helpers.run_depth_sweep(helpers.build_penalty_qubo(Q, q, c, S, LAM), [1], Q, q, c, S, seeds=[0])
    assert list(result) == list(helpers.METRICS)
    assert all(values.shape == (1, 1) and 0 < values <= 1 for values in result.values())

    # If every choice of sources has the same f, every feasible sample is optimal.
    flat = np.zeros((N, N)), np.zeros(N), 1.0
    result = helpers.run_depth_sweep(helpers.build_penalty_qubo(*flat, S, LAM), [1], *flat, S, seeds=[0])
    assert result["ar"] == pytest.approx(1) and result["normalized_ar"] == pytest.approx(1)
    assert 0 < result["feasibility"] <= 1 and result["p_optimal"] == pytest.approx(result["feasibility"])
