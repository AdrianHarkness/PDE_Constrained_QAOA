"""
Shared utilities for PDE-constrained QAOA experiments.

Sections:
    - Data Loading
    - Problem Setup (QUBO generation, penalty, BQO, cost scaling)
    - QAOA Components (initial states, mixers, callbacks)
    - Execution (parallel optimizer runner)
    - Sample Processing & Analysis
    - Plotting
    - Depth Sweep & Resource Estimation
    - Landscape at depth 1 (exact simulation)
"""

import copy
import math
import time
import concurrent.futures
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import scipy.io
from scipy.optimize import minimize as scipy_minimize
import matplotlib.pyplot as plt
from matplotlib import patheffects as path_effects
from matplotlib.colors import LogNorm, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator, MultipleLocator, NullLocator, PercentFormatter, StrMethodFormatter

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeAlmadenV2

from qiskit_optimization.minimum_eigensolvers import QAOA, NumPyMinimumEigensolver
from qiskit_optimization.optimizers import COBYLA
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.problems import QuadraticProgram


# ============================================================
# Data Loading
# ============================================================

def boundary_nodes(n_nodes):
    """Boolean mask of the boundary nodes of a square, lexicographically ordered grid."""
    side = math.isqrt(n_nodes)
    if side**2 != n_nodes:
        raise ValueError(f"Expected a square grid, got {n_nodes} nodes")
    mask = np.ones((side, side), dtype=bool)
    mask[1:-1, 1:-1] = False
    return mask.ravel()


def load_pde_data(mat_path):
    """Load PDE-QUBO data from a .mat file.

    Returns (Phi, M, Kinv, yhat_vec) as dense NumPy arrays:
        Phi      - source functions at the grid nodes, one column per binary variable
        M        - mass matrix, without any boundary-condition modification
        Kinv     - inverse of the interior stiffness block, zero in boundary rows/cols
                   (so it is singular by design)
        yhat_vec - desired state at the grid nodes

    The states Kinv @ M @ Phi must vanish on the boundary. Files exported before
    this was fixed (QUBO_3.mat, QUBO_4.mat) have identity boundary rows in M and
    Kinv instead, which makes the states equal Phi there; they raise ValueError.
    """
    data = scipy.io.loadmat(mat_path)
    Phi = np.array(data["Phi"])
    M = np.array(data["M"].toarray())
    Kinv = np.array(data["Kinv"])
    yhat_vec = np.array(data["yhat_vec"]).squeeze()

    states = np.abs(Kinv @ M @ Phi)
    boundary_max = states[boundary_nodes(len(Phi))].max()
    if boundary_max > 1e-10 * states.max():
        raise ValueError(
            f"{mat_path}: states Kinv @ M @ Phi reach {boundary_max:.3g} on the boundary "
            "but must be 0 there. This is an old-format file whose M and Kinv have "
            "identity boundary rows. Load the matching *_corrected.mat file instead, "
            "or create it with correct_qubo_data.py."
        )
    return Phi, M, Kinv, yhat_vec


# ============================================================
# Problem Setup
# ============================================================

def generate_pde_qubo(M, Kinv, Phi, yd):
    """Build Q, q, c with u'Qu + q'u + c = 1/2 (y - yd)' M (y - yd), y = Kinv M Phi u.

    Expects M and Kinv as returned by load_pde_data (unmodified M, zero-padded Kinv).
    """
    Q = np.array(0.5 * (Phi.T @ M @ Kinv @ M @ Kinv @ M @ Phi))
    q = np.array(0.5 * (-(yd.T @ M @ Kinv @ M @ Phi).T - (Phi.T @ M @ Kinv.T @ M @ yd)))
    c = np.array(0.5 * yd.T @ M @ yd)
    return Q, q, c


def pad_zeros(Q, q, n_extra):
    """Zero-pad Q and q with n_extra additional variables."""
    n = Q.shape[0]
    total = n + n_extra
    padded_Q = np.zeros((total, total))
    padded_Q[:n, :n] = Q
    padded_q = np.zeros(total)
    padded_q[:n] = q
    return padded_Q, padded_q


def compute_lambda(Q, q, c, s):
    """Tight penalty weight ub - lb.

    lb is the minimum of the cost over the box [0, 1]^n. ub is its value after rounding the
    minimizer: the s largest entries become 1 and the rest 0. Entries that are 0 stay 0, also
    if fewer than s are left. Of equal entries, the first ones count as larger.
    """
    result = scipy_minimize(lambda u: u @ Q @ u + q @ u + c, np.zeros(len(q)),
                            jac=lambda u: (Q + Q.T) @ u + q, bounds=[(0, 1)] * len(q),
                            method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Relaxed problem did not converge: {result.message}")
    relaxed = result.x.round(6)  # solver noise must not decide between equal entries

    largest = np.argsort(-relaxed, kind="stable")[:s]
    rounded = np.zeros(len(q))
    rounded[largest[relaxed[largest] > 0]] = 1
    return rounded @ Q @ rounded + q @ rounded + c - result.fun


def build_penalty_matrices(Q, q, c, s, lam):
    """Build raw penalty QUBO matrices with binary-expansion slack.

    Returns (Q_total, q_total, c_total, total_vars).
    """
    n = q.shape[0]
    log_s = int(np.ceil(np.log2(s + 1)))
    total_vars = n + log_s

    padded_Q = np.zeros((total_vars, total_vars))
    padded_Q[:n, :n] = Q
    padded_q = np.zeros(total_vars)
    padded_q[:n] = q

    e = np.ones(n)
    a = np.array([2**j for j in range(log_s)])
    t = np.concatenate([e, a])

    Q_total = padded_Q + lam * np.outer(t, t)
    q_total = padded_q + lam * (-2 * s * t)
    c_total = float(c + lam * s**2)
    return Q_total, q_total, c_total, total_vars


def build_penalty_qubo(Q, q, c, s, lam, name="Penalty QUBO"):
    """Build penalty QUBO as a QuadraticProgram (unconstrained)."""
    Q_total, q_total, c_total, total_vars = build_penalty_matrices(Q, q, c, s, lam)
    qp = QuadraticProgram(name)
    for i in range(total_vars):
        qp.binary_var(name=f"x{i}")
    qp.minimize(constant=c_total, linear=q_total, quadratic=Q_total)
    return qp


def build_bqo_matrices(Q, q, c, s):
    """Build raw padded matrices for BQO (n + s variables, no constraint).

    Returns (padded_Q, padded_q, c, total_vars).
    """
    n = q.shape[0]
    total = n + s
    padded_Q = np.zeros((total, total))
    padded_Q[:n, :n] = Q
    padded_q = np.zeros(total)
    padded_q[:n] = q
    return padded_Q, padded_q, float(c), total


def build_bqo(Q, q, c, s, constraint_sense="==", name="PDE constrained BQO"):
    """Build constrained BQO as a QuadraticProgram with Hamming weight constraint.

    Args:
        constraint_sense: "==" or "<=" for the Hamming weight constraint.
    """
    padded_Q, padded_q, c_val, total_vars = build_bqo_matrices(Q, q, c, s)
    qp = QuadraticProgram(name)
    for i in range(total_vars):
        qp.binary_var(name=f"x{i}")
    qp.linear_constraint(
        linear={f"x{i}": 1 for i in range(total_vars)},
        sense=constraint_sense,
        rhs=s,
        name="hamming_weight",
    )
    qp.minimize(constant=c_val, linear=padded_q, quadratic=padded_Q)
    return qp


def cost_scale(Q, q):
    """Typical Ising coefficient of u'Qu + q'u: sqrt(mean(J^2) + mean(h^2)) over the nonzero ones.

    J_ij are the couplings and h_i the fields after u = (1 - z) / 2, as in to_ising().
    A cost without any gives 1.
    """
    A = (Q + Q.T) / 2
    J = A[np.triu_indices(len(q), 1)] / 2
    h = -(q + A.sum(axis=1)) / 2
    zero = 1e-9 * max(np.abs(A).max(), np.abs(q).max())  # rounding noise, qubits without a cost
    total = sum(np.mean(v[np.abs(v) > zero] ** 2) for v in (J, h) if (np.abs(v) > zero).any())
    return float(np.sqrt(total)) or 1.0


def scale_cost(model):
    """Copy of a QuadraticProgram with its objective divided by cost_scale, for training.

    gamma multiplies the cost, so this makes the same angles mean the same for every model.
    The best solution and the states QAOA can reach stay the same.
    """
    scaled = copy.deepcopy(model)
    objective = scaled.objective
    Q, q = objective.quadratic.to_array(), objective.linear.to_array()
    scale = cost_scale(Q, q)
    objective.constant /= scale
    objective.linear = q / scale
    objective.quadratic = Q / scale
    return scaled


def training_values_in_cost_units(values, model):
    """Values logged while training on scale_cost(model), as the cost of *model* itself.

    QAOA reports them without the constant term and as complex numbers.
    """
    objective = model.objective
    scale = cost_scale(objective.quadratic.to_array(), objective.linear.to_array())
    return np.real(values) * scale + model.to_ising()[1]


def guessing_cost(model, ones=None):
    """Mean cost of *model* over all bitstrings, or over those with exactly *ones* ones."""
    n = model.get_num_vars()
    single = 1 / 2 if ones is None else ones / n
    pair = 1 / 4 if ones is None else ones * (ones - 1) / (n * (n - 1))
    Q, q = model.objective.quadratic.to_array(), model.objective.linear.to_array()
    diagonal = np.trace(Q)
    return float(model.objective.constant + single * (q.sum() + diagonal) + pair * (Q.sum() - diagonal))


# ============================================================
# QAOA Components
# ============================================================

def prepare_dicke_state(n, s):
    """
    Dicke state: equal superposition of all n-qubit strings with exactly s ones.

    Split-and-cyclic-shift circuit of Bärtschi & Eidenbenz (2019, arXiv:1904.07358):
    O(n s) CNOTs, no ancillas, no resets.
    """
    if not 0 <= s <= n:
        raise ValueError(f"need 0 <= s <= n, got n={n}, s={s}")
    ones = min(s, n - s)  # the cheaper of s ones and s zeros
    qc = QuantumCircuit(n)
    for i in range(n - ones, n):
        qc.x(i)
    for m in range(n, 1, -1):  # split on qubit m-1, then continue on the first m-1 qubits
        last = m - 1
        for k in range(1, min(ones, m - 1) + 1):
            target, control = m - k - 1, m - k
            angle = 2 * math.acos(math.sqrt(k / m))
            qc.cx(target, last)
            if k == 1:
                qc.cry(angle, last, target)
            else:  # RY controlled on both control and last
                for sign, ctrl in ((1, control), (-1, last), (1, control), (-1, last)):
                    qc.ry(sign * angle / 4, target)
                    qc.cx(ctrl, target)
            qc.cx(target, last)
    if ones < s:
        for i in range(n):
            qc.x(i)
    return qc


def build_ring_xy_mixer(n_qubits, param_name="β"):
    """Ring-topology XY mixer: RXX + RYY on adjacent qubit pairs."""
    beta = Parameter(param_name)
    qc = QuantumCircuit(n_qubits, name="Ring XY Mixer")
    for idx in range(n_qubits):
        idy = (idx + 1) % n_qubits
        qc.rxx(2 * beta, idx, idy)
        qc.ryy(2 * beta, idx, idy)
        qc.barrier()
    return qc


def build_full_xy_mixer(n_qubits, param_name="β"):
    """All-to-all XY mixer: RXX + RYY on every qubit pair."""
    beta = Parameter(param_name)
    qc = QuantumCircuit(n_qubits, name="Full XY Mixer")
    for idx in range(n_qubits):
        for idy in range(idx):
            qc.rxx(2 * beta, idx, idy)
            qc.ryy(2 * beta, idx, idy)
            qc.barrier()
    return qc


def initial_angles(depth, rng):
    """Starting angles (gammas, betas): a linear ramp, each angle scaled by a random 0.8 to 1.2.

    As in annealing, the cost is turned up (gamma to 1) while the mixer is turned down
    (beta from -0.6 to 0). beta is negative because the start state is at (X mixer) or near
    (ring XY mixer) the top of the mixer's spectrum, while the cost is minimized.
    """
    t = (np.arange(depth) + 0.5) / depth
    jitter = rng.uniform(0.8, 1.2, 2 * depth)
    return 1.0 * t * jitter[:depth], -0.6 * (1 - t) * jitter[depth:]


def qiskit_initial_point(depth, rng):
    """initial_angles as one array for QAOA(initial_point=...), which wants betas before gammas."""
    gammas, betas = initial_angles(depth, rng)
    return np.concatenate([betas, gammas])


def training_optimizer():
    """Optimizer for the angles. Its first step (0.1 per angle) is small enough to keep the
    ramp start, and 250 evaluations is about what SPSA uses by default."""
    return COBYLA(rhobeg=0.1, maxiter=250)


class RestartedCOBYLA(COBYLA):
    """COBYLA that starts again from where it stopped until about maxiter evaluations are used.

    COBYLA can only shrink its base step. Shot noise makes it do so too early, and it stops
    after about 40 evaluations at depth 3. Every restart begins with a step of rhobeg again.
    """

    def __init__(self, rhobeg, tol, maxiter):
        super().__init__(rhobeg=rhobeg, tol=tol, maxiter=maxiter)
        self._rhobeg, self._tol, self._maxiter = rhobeg, tol, maxiter

    def minimize(self, fun, x0, jac=None, bounds=None):
        used = 0
        while True:
            run = COBYLA(rhobeg=self._rhobeg, tol=self._tol, maxiter=self._maxiter - used)
            result = run.minimize(fun, x0, jac, bounds)
            x0, used = result.x, used + result.nfev
            if self._maxiter - used < len(x0) + 2:  # COBYLA needs this many
                result.nfev = used
                return result


def depth_sweep_optimizer():
    """Optimizer for run_depth_sweep. Its steps (0.4, then 0.04 per angle) stay large enough to
    change the cost by more than the noise of 10,000 shots."""
    return RestartedCOBYLA(rhobeg=0.4, tol=0.04, maxiter=250)


def make_callback(store):
    """Create a QAOA optimization callback that logs to *store*."""
    def callback(eval_count, parameters, value, metadata):
        store["evals"].append(eval_count)
        store["values"].append(value)
    return callback


# ============================================================
# Classical Solve
# ============================================================

def solve_classically(model):
    """Exact solve via NumPyMinimumEigensolver. Returns the result object."""
    solver = NumPyMinimumEigensolver()
    opt = MinimumEigenOptimizer(solver)
    return opt.solve(model)


# ============================================================
# Execution
# ============================================================

def run_optimizer(optimizer, name, model):
    """Thin wrapper for ThreadPoolExecutor compatibility."""
    result = optimizer.solve(model)
    return {"name": name, "result": result}


def run_parallel_qaoa(noiseless_opt, noisy_opt, model):
    """Run noiseless and noisy QAOA in parallel via threads.

    Returns (noiseless_result, noisy_result).
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        f_clean = executor.submit(run_optimizer, noiseless_opt, "Noiseless", model)
        f_noisy = executor.submit(run_optimizer, noisy_opt, "Noisy", model)
        return f_clean.result()["result"], f_noisy.result()["result"]


def setup_noiseless_backend():
    """Return (backend, pass_manager) for noiseless Aer simulation."""
    backend = AerSimulator()
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    return backend, pm


def setup_noisy_backend(seed=None):
    """Return (backend, pass_manager, noise_model) from FakeAlmadenV2.

    *seed* fixes which physical qubits the circuit is placed on; it changes the noise.
    """
    noisy_backend = AerSimulator.from_backend(FakeAlmadenV2())
    pm = generate_preset_pass_manager(optimization_level=3, backend=noisy_backend, seed_transpiler=seed)
    noise_model = noisy_backend.options.noise_model
    return noisy_backend, pm, noise_model


# ============================================================
# Sample Processing & Analysis
# ============================================================

METRICS = {  # name in score_samples -> name in tables
    "feasibility": "Feasible",
    "ar": "Approx. ratio",
    "normalized_ar": "Normalized ratio",
    "p_optimal": "Chance of optimum",
}


def original_objective(u, Q, q, c):
    """f(u) = u'Qu + q'u + c for the original variables only, without any penalty."""
    return float(u @ Q @ u + q @ u + c)


def process_samples(samples, Q, q, c, sort=True):
    """Strip x to the original variables u and set fval to the original objective f(u).

    Extra bits (penalty slack, XY slack qubits) are bookkeeping and never affect fval.
    An infeasible sample can score below the constrained optimum, so the first sample
    after sorting is not the best solution: use best_feasible_sample for that.
    """
    n = len(q)
    for samp in samples:
        samp.x = samp.x[:n]
        samp.fval = original_objective(samp.x, Q, q, c)
    if sort:
        samples.sort(key=lambda s: s.fval)
    return samples


def filter_feasible(samples, s, n_vars=None):
    """Return samples where Hamming weight of first *n_vars* bits <= s."""
    if n_vars is None:
        return [samp for samp in samples if sum(samp.x) <= s]
    return [samp for samp in samples if sum(samp.x[:n_vars]) <= s]


def best_feasible_sample(samples, s, n_vars=None):
    """Feasible sample with the lowest fval, or None if no sample is feasible."""
    return min(filter_feasible(samples, s, n_vars), key=lambda samp: samp.fval, default=None)


def feasible_choices(Q, q, c, s):
    """All ways to switch on at most s sources, as rows of 0/1, and their objective values."""
    n = len(q)
    chosen = [on for size in range(s + 1) for on in combinations(range(n), size)]
    choices = np.zeros((len(chosen), n))
    for row, on in enumerate(chosen):
        choices[row, list(on)] = 1
    return choices, np.array([original_objective(u, Q, q, c) for u in choices])


def _quality(f, probability, all_f):
    """Metrics of feasible choices with values *f*, given f of every feasible choice."""
    feasibility = float(np.sum(probability))
    if feasibility == 0:
        return {"feasibility": 0.0, "ar": np.nan, "normalized_ar": np.nan, "p_optimal": 0.0}
    weight = probability / feasibility
    best, worst = all_f.min(), all_f.max()
    # If every feasible choice is equally good, all of them are optimal.
    normalized = (worst - f) / (worst - best) if worst > best else np.ones(len(f))
    return {
        "feasibility": feasibility,
        "ar": float(weight @ (best / f)),
        "normalized_ar": float(weight @ normalized),
        "p_optimal": float(probability[np.isclose(f, best, rtol=1e-9)].sum()),
    }


def score_samples(samples, Q, q, c, s):
    """Quality of samples that went through process_samples, with the METRICS as keys.

    feasibility    chance that a sample has at most s sources on
    ar             approximation ratio f_opt / f, mean over the feasible samples
    normalized_ar  (f_worst - f) / (f_worst - f_opt), mean over the feasible samples:
                   1 is the best feasible choice, 0 the worst
    p_optimal      chance that a sample is the best feasible choice

    Without any feasible sample the two ratios are undefined (nan).
    """
    feasible = filter_feasible(samples, s)
    return _quality(np.array([samp.fval for samp in feasible]),
                    np.array([samp.probability for samp in feasible]),
                    feasible_choices(Q, q, c, s)[1])


def guessing_baseline(Q, q, c, s):
    """The METRICS that random guessing reaches.

    feasibility is that of a random bitstring. The other metrics are those of a random
    feasible choice, so they show what a method adds beyond respecting the source limit.
    """
    _, f = feasible_choices(Q, q, c, s)
    guess = _quality(f, np.full(len(f), 1 / len(f)), f)
    guess["feasibility"] = len(f) / 2 ** len(q)
    return guess


def print_results(rows):
    """Table of METRICS, one row per entry of *rows* (name -> metrics)."""
    width = max(map(len, rows))
    print(" " * width + "".join(f"  {METRICS[key]:>19}" for key in METRICS))
    for name, metrics in rows.items():
        cells = []
        for key in METRICS:
            value = metrics[key]
            if np.isnan(value):
                cells.append("no feasible samples")
            else:
                cells.append(f"{value:.3f}" if key in ("ar", "normalized_ar") else f"{100 * value:.2f}%")
        print(f"{name:<{width}}" + "".join(f"  {cell:>19}" for cell in cells))


def source_label(u):
    """The sources that are on, counted from 0 like the variables: '0, 14'."""
    return ", ".join(str(i) for i in np.flatnonzero(np.asarray(u) > 0.5)) or "none"


def merge_choices(samples):
    """Total probability of every choice of sources: {tuple of 0/1: (probability, f)}, likeliest first.

    After process_samples several samples can hold the same sources, because they
    differed only in their extra bits.
    """
    merged = {}
    for samp in samples:
        key = tuple(int(v) for v in samp.x)
        merged[key] = (merged.get(key, (0.0,))[0] + samp.probability, samp.fval)
    return dict(sorted(merged.items(), key=lambda item: (-item[1][0], item[1][1])))


# ============================================================
# Plotting
# ============================================================

def plot_pde_inputs(Phi, M, Kinv, yhat_vec):
    """2x2 heatmap overview of PDE input matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, mat, title in [
        (axes[0, 0], Phi, "Phi: sources (one per column)"),
        (axes[0, 1], M, "M: mass matrix"),
        (axes[1, 0], Kinv, "Kinv: inverse stiffness matrix"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap="viridis")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    side = math.isqrt(len(yhat_vec))
    im = axes[1, 1].imshow(yhat_vec.reshape(side, side), origin="lower", cmap="viridis")
    axes[1, 1].set_title("yhat_vec: target state, drawn on the grid")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    fig.suptitle("QUBO Inputs Overview", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


COLORS = {"penalty": "#257de0", "naive": "#4a3aa7", "xy": "#f47230"}  # as in results/progress.png
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def _faint(color):
    """Very light tint of *color*, for infeasible samples (opaque, so gridlines do not shine through)."""
    return tuple(1 - 0.22 * (1 - v) for v in to_rgb(color))


def _style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _percent(ax_axis):
    ax_axis.set_major_formatter(PercentFormatter(1, decimals=None))


def _finish(fig, save_path):
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    return fig


def plot_choices(Phi, yhat_vec, Q, q, c, s, title="", save_path=None):
    """Where the sources sit, and the approximation ratio of every choice of one or two of them.

    For s = 2 the right panel shows every feasible choice except "all off".
    """
    n = len(q)
    f = feasible_choices(Q, q, c, s)[1]
    single = np.diag(Q) + q + float(c)
    pair = single[:, None] + single[None, :] - float(c) + Q + Q.T
    ratio = f.min() / np.where(np.eye(n, dtype=bool), single, pair)
    order = np.argsort(single)  # best source first
    visible = np.tri(n, dtype=bool) if s >= 2 else np.eye(n, dtype=bool)
    shown = np.where(visible, ratio[np.ix_(order, order)], np.nan)

    fig, (ax, grid) = plt.subplots(1, 2, figsize=(13, 5.9), dpi=150, layout="constrained")

    side = math.isqrt(len(yhat_vec))
    ax.imshow(yhat_vec.reshape(side, side), origin="lower", extent=(0, 1, 0, 1),
              interpolation="bilinear", cmap="Greys", vmin=0, vmax=1.6 * yhat_vec.max())
    places = {}  # sources can share a grid point
    for i, peak in enumerate(Phi.argmax(axis=0)):
        places.setdefault((peak % side / (side - 1), peak // side / (side - 1)), []).append(i)
    for (x, y), here in places.items():
        ax.plot(x, y, "o", color=INK, markersize=5)
        ax.annotate(", ".join(map(str, here)), (x, y), textcoords="offset points",
                    xytext=(0, 5), ha="center", fontsize=9)
    ax.set(xticks=[0, 1], yticks=[0, 1])
    ax.set_title("Where the sources sit (dots: centers, grey: target state)", fontsize=10, loc="left")

    image = grid.imshow(shown, cmap="viridis")
    fig.colorbar(image, ax=grid, shrink=0.8, label=r"Approximation ratio $f_\mathrm{opt}\,/\,f$")
    note = f"{np.sum(f.min() / f > 0.95)} of {len(f)} feasible choices\nare within 5% of the optimum"
    best = np.argwhere(np.isclose(shown, 1, rtol=1e-9))
    if len(best):
        grid.plot(best[:, 1], best[:, 0], "*", color="white", markeredgecolor=INK, markersize=15)
        note = "Star: optimum\n" + note
    grid.text(0.98, 0.97, note, transform=grid.transAxes, ha="right", va="top", fontsize=10, color=INK, linespacing=1.5)
    grid.set(xticks=range(n), yticks=range(n), xticklabels=order, yticklabels=order,
             xlabel="One source (strongest on its own first)", ylabel="Other source")
    grid.spines[:].set_visible(False)
    grid.set_title("How good each choice is (diagonal: that source alone)", fontsize=10, loc="left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    return _finish(fig, save_path)


def plot_convergence(convergence, levels, color, title="", ylabel="Mean cost of the samples", save_path=None):
    """Training cost per evaluation.

    convergence  name -> cost values, in the units of the levels
    levels       name -> cost to mark with a dashed line, such as random guessing
    """
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    for (name, values), style in zip(convergence.items(), ("-", ":")):
        ax.plot(np.arange(1, len(values) + 1), values, style, color=color, linewidth=2, label=name)
    for name, level in levels.items():
        lowest = level == min(levels.values())  # its label goes below the line, away from the curves
        ax.axhline(level, color=MUTED, linestyle="--", linewidth=1)
        ax.annotate(f"{name}: {level:.2f}", (1, level), xycoords=("axes fraction", "data"),
                    xytext=(0, -3 if lowest else 3), textcoords="offset points", ha="right",
                    va="top" if lowest else "bottom", fontsize=9, color=MUTED)
    ax.margins(y=0.12)
    ax.set_xlabel("Evaluation of the circuit during training")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.01, 0.98), ncols=2)
    _style(ax)
    fig.tight_layout()
    return _finish(fig, save_path)


def plot_approx_ratio_and_hamming(samples, noisy_samples, Q, q, c, s, color, title="", save_path=None):
    """Histograms of f_opt / f and of the number of sources on, noiseless above noisy.

    Bars are shares of all samples: solid for feasible samples, faint for infeasible ones.
    An infeasible sample can score above 1, because it uses more sources than allowed.
    """
    guess, best = guessing_baseline(Q, q, c, s), feasible_choices(Q, q, c, s)[1].min()
    runs = []
    for name, group in (("Noiseless", samples), ("Noisy", noisy_samples)):
        size = np.array([sum(samp.x) for samp in group])
        runs.append((name, np.array([best / samp.fval for samp in group]), size, size <= s,
                     np.array([samp.probability for samp in group]), score_samples(group, Q, q, c, s)))

    top = max(1.0, *(ratio.max() for _, ratio, *_ in runs))
    # Shifted by a hair so that the optimum, at exactly 1, falls in the bar that ends at 1.
    ratio_bins = np.arange(0, np.ceil(top / 0.05 - 1e-6) + 1) * 0.05 + 1e-9
    size_bins = np.arange(-0.5, len(q) + 1)
    colors = [color, _faint(color)]

    def histogram(ax, values, feasible, weights, bins):
        heights = [np.histogram(values[m], bins, weights=weights[m])[0] for m in (feasible, ~feasible)]
        gap = 0.1 * (bins[1] - bins[0])
        ax.bar(bins[:-1] + gap / 2, heights[0], bins[1] - bins[0] - gap, align="edge", color=colors[0])
        ax.bar(bins[:-1] + gap / 2, heights[1], bins[1] - bins[0] - gap, align="edge",
               bottom=heights[0], color=colors[1])
        ax.set_ylim(0, 1.18 * sum(heights).max())

    fig = plt.figure(figsize=(11, 7.4), dpi=200)
    grid = fig.add_gridspec(2, 2, left=0.07, right=0.985, top=0.86, bottom=0.115, hspace=0.42, wspace=0.13)
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(2)] for row in range(2)])
    for (ax1, ax2), (name, ratio, size, feasible, weights, metrics) in zip(axes, runs):
        share = metrics["feasibility"]
        histogram(ax1, ratio, feasible, weights, ratio_bins)
        histogram(ax2, size, feasible, weights, size_bins)

        ax1.axvline(1, color=INK, linewidth=1)
        ax1.set_xlim(0, ratio_bins[-1])
        ax1.xaxis.set_major_locator(MultipleLocator(0.5))
        ax2.axvline(s + 0.5, color=INK, linewidth=1)
        ax2.set_xlim(-0.6, len(q) + 0.6)
        ax2.set_xticks(range(0, len(q) + 1, 2))
        zoomed = 0 < share < 0.1  # too few feasible samples to see their bars
        for ax, x, label, left in ((ax1, 1, "optimum", zoomed), (ax2, s + 0.5, f"limit: {s} sources", False)):
            ax.annotate(label, (x, 1), xycoords=("data", "axes fraction"), xytext=(-4 if left else 4, -2),
                        textcoords="offset points", ha="right" if left else "left", va="top",
                        fontsize=9, color=INK)
            _percent(ax.yaxis)
            _style(ax)
        ax1.set_ylabel("Share of all samples")

        if share > 0:
            quality = (f"their mean approximation ratio is {metrics['ar']:.3f} "
                       f"(random feasible choice: {guess['ar']:.3f})")
        else:
            quality = "no ratio to report"
        ax1.annotate(name, (0, 1), xycoords="axes fraction", xytext=(0, 24),
                     textcoords="offset points", fontsize=12, fontweight="bold", color=INK)
        ax1.annotate(f"{100 * share:.1f}% of samples are feasible; {quality}", (0, 1),
                     xycoords="axes fraction", xytext=(0, 9), textcoords="offset points",
                     fontsize=10, color=INK)

        if zoomed:
            ax1.set_ylim(0, 1.9 * ax1.get_ylim()[1])
            zoom = ax1.inset_axes([0.58, 0.6, 0.4, 0.31])
            histogram(zoom, ratio[feasible], np.ones(feasible.sum(), bool), weights[feasible], ratio_bins)
            zoom.set_xlim(0.4 if ratio[feasible].min() > 0.4 else 0, 1.02)
            zoom.set_title("Zoom: feasible samples only", fontsize=9, loc="left")
            zoom.tick_params(labelsize=8)
            zoom.yaxis.set_major_locator(MaxNLocator(3))
            _percent(zoom.yaxis)
            _style(zoom)

    axes[1, 0].set_xlabel(r"Approximation ratio $f_{\mathrm{opt}}\,/\,f$")
    axes[1, 1].set_xlabel("Number of sources switched on (Hamming weight)")
    fig.text(0.07, 0.965, title, fontsize=14, fontweight="bold", color=INK)
    fig.legend(handles=[Patch(color=colors[0], label=f"Feasible (at most {s} sources)"),
                        Patch(color=colors[1], label=f"Infeasible (more than {s} sources)")],
               loc="upper right", bbox_to_anchor=(0.99, 1), ncols=2, frameon=False)
    fig.text(0.07, 0.015, "Infeasible samples can score above 1: they beat the optimum only by breaking the source limit.",
             fontsize=9, color=MUTED)
    return _finish(fig, save_path)


def plot_top_choices(samples, noisy_samples, Q, q, c, s, color, title="", top=10, save_path=None):
    """The choices of sources that were sampled most often, noiseless next to noisy."""
    choices, f = feasible_choices(Q, q, c, s)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    for ax, name, group in zip(axes, ("Noiseless", "Noisy"), (samples, noisy_samples)):
        ranked = list(merge_choices(group).items())[:top]
        for row, (u, (probability, value)) in enumerate(ranked):
            feasible = sum(u) <= s
            ax.barh(row, probability, 0.7, color=color if feasible else _faint(color))
            if not feasible:
                note = "infeasible"
            elif np.isclose(value, f.min(), rtol=1e-9):
                note = "optimum"
            else:
                note = f"ratio {f.min() / value:.2f}"
            ax.annotate(note, (probability, row), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK if note == "optimum" else MUTED,
                        fontweight="bold" if note == "optimum" else None)
        ax.axvline(1 / len(f), color=MUTED, linestyle="--", linewidth=1)
        ax.set_yticks(range(len(ranked)), [source_label(u) for u, _ in ranked])
        ax.invert_yaxis()
        ax.margins(x=0.25)
        ax.set_xlim(left=0)
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_xlabel("Share of all samples")
        _percent(ax.xaxis)
        _style(ax, grid="x")
    axes[0].set_ylabel("Sources switched on")
    fig.legend(handles=[Patch(color=color, label="Feasible"),
                        Patch(color=_faint(color), label="Infeasible"),
                        Line2D([], [], color=MUTED, linestyle="--", linewidth=1,
                               label=f"Share of each choice when guessing among the {len(f)} feasible ones")],
               loc="lower center", ncols=3, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    return _finish(fig, save_path)


def plot_solutions(Phi, M, Kinv, yhat_vec, solutions, Q, q, c, title="", save_path=None):
    """Sources, state and miss on the grid for each of *solutions* (name -> 0/1 per source, or None).

    Solutions with the same sources share one row. None (nothing found) is left out.
    """
    rows = {}
    for name, u in solutions.items():
        if u is not None:
            rows.setdefault(tuple(int(v) for v in u), []).append(name)
    side = math.isqrt(len(yhat_vec))
    grids = [[part.reshape(side, side) for part in (Phi @ u, Kinv @ M @ Phi @ u, Kinv @ M @ Phi @ u - yhat_vec)]
             for u in map(np.array, rows)]
    source_max = max(grid[0].max() for grid in grids)
    miss_max = max(np.abs(grid[2]).max() for grid in grids)
    state_max = max(yhat_vec.max(), *(grid[1].max() for grid in grids))
    looks = [dict(cmap="Greys", vmin=0, vmax=source_max), dict(cmap="viridis", vmin=0, vmax=state_max),
             dict(cmap="RdBu_r", vmin=-miss_max, vmax=miss_max)]

    fig, axes = plt.subplots(len(rows), 4, figsize=(13, 0.9 + 3.2 * len(rows)), dpi=150,
                             squeeze=False, layout="constrained")
    for line, (u, names), grid in zip(axes, rows.items(), grids):
        value = original_objective(np.array(u, dtype=float), Q, q, c)
        panels = [grid[0], grid[1], yhat_vec.reshape(side, side), grid[2]]
        for ax, panel, look in zip(line, panels, (looks[0], looks[1], looks[1], looks[2])):
            image = ax.imshow(panel, origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear", **look)
            fig.colorbar(image, ax=ax, shrink=0.8)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
        line[0].set_ylabel("\n= ".join(names), fontsize=11, fontweight="bold")
        line[0].set_title(f"{'Sources ' + source_label(u) if any(u) else 'No sources'} (f = {value:.4f})", fontsize=10)
        line[1].set_title("State they produce", fontsize=10)
        line[2].set_title("Target state", fontsize=10)
        line[3].set_title("State minus target", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    return _finish(fig, save_path)


def _spread(values, depths):
    """Median, lowest and highest value per depth. nan (no feasible samples) stays nan."""
    values = np.asarray(values, dtype=float).reshape(len(depths), -1)
    return np.median(values, axis=1), values.min(axis=1), values.max(axis=1), values.shape[1]


def plot_depth_sweep(depths, ar, feas, title="", save_path=None, guess=None):
    """Dual-panel plot of E[AR] and feasibility probability vs QAOA depth.

    *ar* and *feas* have one row per depth and one column per seed, as run_depth_sweep
    returns them: the line and labels are the median, the band is the min-max range.
    One value per depth also works. *guess* (from guessing_baseline) adds dashed lines.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    for ax, values, key, name, ylabel, marker, color in (
        (axes[0], ar, "ar", "Approximation Ratio", "Expected Approximation Ratio", "o-", "tab:blue"),
        (axes[1], feas, "feasibility", "Feasibility Probability", "Feasibility Probability", "s-", "tab:red"),
    ):
        median, low, high, n_seeds = _spread(values, depths)

        ax.fill_between(depths, low, high, color=color, alpha=0.2, linewidth=0)
        ax.plot(depths, median, marker, color=color, linewidth=2, markersize=8)
        half_width = 0.05 * np.ptp(depths)  # of a label: it must clear the band on both sides too
        for p, v in zip(depths, median):
            if np.isnan(v):
                continue
            below = guess is not None and v < guess[key]  # keep the label off the guessing line
            around = [p - half_width, p, p + half_width]
            edge = np.interp(around, depths, low).min() if below else np.interp(around, depths, high).max()
            ax.annotate(f"{v:.3f}", (p, edge), textcoords="offset points",
                        xytext=(0, -18 if below else 10), ha="center", fontsize=9)
        if guess is not None:
            ax.axhline(guess[key], color=MUTED, linestyle="--", linewidth=1.2,
                       label=f"Random guessing ({guess[key]:.3f})")
            ax.legend(loc="lower right" if guess[key] > 0.2 else "center right", fontsize=9)
        ax.set_xlabel("QAOA Depth (P)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        spread = f"\nmedian and range of {n_seeds} seeds" if n_seeds > 1 else ""
        ax.set_title(f"{name} vs Depth{spread}")
        ax.set_xticks(depths)
        ax.set_ylim(0, 1.12)  # room for a label above 1
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return _finish(fig, save_path)


def plot_depth_comparison(depths, sweeps, guess, title="", save_path=None):
    """All models in one figure: normalized ratio, feasibility and chance of the optimum vs depth.

    sweeps  name -> (result of run_depth_sweep, color)
    guess   from guessing_baseline
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=150)
    n_seeds = 1
    for ax, key, name, note in zip(
        axes, ("normalized_ar", "feasibility", "p_optimal"),
        ("Normalized approximation ratio", "Feasibility", "Chance of the optimum"),
        ("feasible samples: 1 = best choice, 0 = worst", "samples within the source limit", "per sample"),
    ):
        for (label, (result, color)), marker in zip(sweeps.items(), "osD^v"):
            median, low, high, n_seeds = _spread(result[key], depths)
            ax.fill_between(depths, low, high, color=color, alpha=0.18, linewidth=0)
            ax.plot(depths, median, marker + "-", color=color, linewidth=2, markersize=7,
                    markeredgecolor="white", label=label)
        ax.axhline(guess[key], color=MUTED, linestyle="--", linewidth=1.2, label="Random guessing")
        ax.set_title(f"{name}\n", loc="left", fontsize=12, fontweight="bold")
        ax.annotate(note, (0, 1), xycoords="axes fraction", xytext=(0, 7),
                    textcoords="offset points", fontsize=9, color=MUTED)
        ax.set_xlabel("QAOA depth")
        ax.set_xticks(depths)
        _style(ax)
        if key == "p_optimal":
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(0, 1.05)
        if key != "normalized_ar":
            _percent(ax.yaxis)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=len(sweeps) + 1, frameon=False)
    fig.suptitle(f"{title} (median and range of {n_seeds} seeds)" if n_seeds > 1 else title,
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return _finish(fig, save_path)


def plot_landscapes(gammas, betas, models, title="", save_path=None):
    """Mean cost (top) and chance of the optimum (bottom) over the depth-1 angles, one column per model.

    *models*: name -> dict with maps (from evaluate), points (from landscape_points) and
    guess, the values of "cost" and "p_optimal" that random guessing reaches.
    Yellow is good in every panel.
    """
    looks = {  # hollow markers, so that points on top of each other stay visible
        "Start of training": dict(marker="o", markersize=19),
        "End of training": dict(marker="x", markersize=5),
        "Lowest cost on the map": dict(marker="s", markersize=11),
        "Best chance on the map": dict(marker="^", markersize=9),
    }
    outline = [path_effects.Stroke(linewidth=3.5, foreground="white"), path_effects.Normal()]

    fig, axes = plt.subplots(2, len(models), figsize=(6.6 * len(models), 8.6), dpi=150,
                             squeeze=False, layout="constrained", sharex=True, sharey=True)
    for column, (name, model) in zip(axes.T, models.items()):
        for ax, key, label in zip(column, ("cost", "p_optimal"), ("Mean cost", "Chance of the optimum")):
            values, guess = model["maps"][key], model["guess"][key]
            low, high = min(values.min(), guess), max(values.max(), guess)
            log = key == "cost" and high > 10 * low
            image = ax.pcolormesh(gammas, betas, values, cmap="viridis_r" if key == "cost" else "viridis",
                                  norm=LogNorm(low, high) if log else Normalize(low, high if key == "cost" else 1.03 * high))
            bar = fig.colorbar(image, ax=ax, label=label + (" (log scale)" if log else ""))
            bar.ax.axhline(guess, color="white", linewidth=4)
            bar.ax.axhline(guess, color=INK, linewidth=1.5, linestyle=(0, (2, 1)))
            if key == "p_optimal":
                _percent(bar.ax.yaxis)
                if values.max() > guess:
                    ax.contour(gammas, betas, values, [guess], colors="white", linewidths=0.8, linestyles="dashed")
            elif log:
                bar.ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                bar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
                bar.ax.yaxis.set_minor_locator(NullLocator())
            for point, (gamma, beta) in model["points"].items():
                ax.plot(gamma, beta, linestyle="none", markerfacecolor="none", markeredgecolor=INK,
                        markeredgewidth=1.6, path_effects=outline, clip_on=False, **looks[point])
        column[0].set_title(name, fontsize=12, fontweight="bold", loc="left")
        column[1].set_xlabel(r"$\gamma$ (cost angle, in training units)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\beta$ (mixer angle)")
        ax.set_yticks(np.pi / 4 * np.arange(-2, 3), [r"$-\pi/2$", r"$-\pi/4$", "0", r"$\pi/4$", r"$\pi/2$"])

    handles = [Line2D([], [], linestyle="none", markerfacecolor="none", markeredgecolor=INK,
                      markeredgewidth=1.6, label=point, **look | {"markersize": 0.7 * look["markersize"]}) for point, look in looks.items()]
    handles.append(Line2D([], [], color=INK, linewidth=1.5, linestyle=(0, (2, 1)), label="Random guessing"))
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    return _finish(fig, save_path)


# ============================================================
# Depth Sweep & Resource Estimation
# ============================================================

class ReseedingSampler(SamplerV2):
    """SamplerV2 that draws a new seed from *rng* for every run call.

    SamplerV2(seed=...) reuses its seed, so every evaluation would see the same shot noise.
    """

    def __init__(self, rng, **kwargs):
        super().__init__(**kwargs)
        self._rng = rng

    def run(self, pubs, *, shots=None):
        call = copy.copy(self)  # the job reads the seed later, in its own thread
        call._seed = int(self._rng.integers(2**31))
        return super(ReseedingSampler, call).run(pubs, shots=shots)


def run_depth_sweep(model, depths, Q, q, c, s,
                    model_name="", initial_state=None, mixer=None, seeds=range(5)):
    """Run noiseless QAOA at each depth and seed and score the samples.

    Training minimizes *model* with its cost scaled by scale_cost; samples are scored
    with the original objective (Q, q, c). The seed sets the starting angles and the shots:
    the same arguments give the same results.

    Returns the metrics of score_samples, each of shape (len(depths), len(seeds)).
    """
    results = {key: np.zeros((len(depths), len(seeds))) for key in METRICS}
    scaled_model = scale_cost(model)

    for i, p in enumerate(depths):
        t0 = time.time()

        backend = AerSimulator()
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend)

        for j, seed in enumerate(seeds):
            qaoa_kwargs = dict(
                sampler=ReseedingSampler(np.random.default_rng([seed, p]), default_shots=10_000),
                optimizer=depth_sweep_optimizer(),
                reps=p,
                initial_point=qiskit_initial_point(p, np.random.default_rng(seed)),
                aggregation=0.25,
                pass_manager=pm,
            )
            if initial_state is not None:
                qaoa_kwargs["initial_state"] = initial_state
            if mixer is not None:
                qaoa_kwargs["mixer"] = mixer

            qaoa = QAOA(**qaoa_kwargs)
            qaoa_opt = MinimumEigenOptimizer(qaoa)
            result = qaoa_opt.solve(scaled_model)
            samples = process_samples(result.samples, Q, q, c)
            for key, value in score_samples(samples, Q, q, c, s).items():
                results[key][i, j] = value

        elapsed = time.time() - t0
        ar, feas = (f"{np.median(v):.4f} ({v.min():.4f}-{v.max():.4f})"
                    for v in (results["ar"][i], results["feasibility"][i]))
        print(f"  [{model_name}] P={p}: E[AR]={ar}, Feas={feas} ({elapsed:.1f}s)")

    return results


def estimate_resources(model, depths, model_name, initial_state=None, mixer=None):
    """Transpiled circuit depth and 2-qubit depth vs QAOA depth.

    Returns (total_depths, two_qubit_depths).
    """
    import qiskit
    from qiskit.circuit.library import QAOAAnsatz

    print(f"\nResource Estimation for {model_name}")
    print(f"{'P':<6} | {'Circuit Depth':<14} | {'2-Qubit Depth':<14}")
    print("-" * 40)

    operator, _offset = model.to_ising()
    depth_list, depth_2q_list = [], []

    for p in depths:
        ansatz = QAOAAnsatz(
            cost_operator=operator, reps=p,
            initial_state=initial_state, mixer_operator=mixer,
        )
        params = [0.1] * ansatz.num_parameters
        qc = ansatz.assign_parameters(params)
        transpiled = qiskit.transpile(qc, basis_gates=["u", "cx"], optimization_level=3)

        d = transpiled.depth()
        d2q = transpiled.depth(filter_function=lambda inst: inst.operation.num_qubits == 2)
        depth_list.append(d)
        depth_2q_list.append(d2q)
        print(f"{p:<6} | {d:<14} | {d2q:<14}")

    return depth_list, depth_2q_list


# ============================================================
# Landscape at depth 1 (exact simulation, no Qiskit needed at runtime)
# ============================================================

def precompute_costs(Q_mat, q_vec, const, n_qubits):
    """Vectorized QUBO cost for every 2^n bitstring."""
    N = 2**n_qubits
    indices = np.arange(N, dtype=np.int64)
    bits = np.array([((indices >> j) & 1) for j in range(n_qubits)], dtype=np.float64).T
    return np.einsum("bi,ij,bj->b", bits, Q_mat, bits) + bits @ q_vec + const


def apply_rx_all(state, theta, n_qubits):
    """In-place RX(theta) on every qubit of a statevector."""
    c, s_ = np.cos(theta / 2), np.sin(theta / 2)
    for q in range(n_qubits):
        sv = state.reshape(2**(n_qubits - q - 1), 2, 2**q)
        old_0, old_1 = sv[:, 0, :].copy(), sv[:, 1, :].copy()
        sv[:, 0, :] = c * old_0 - 1j * s_ * old_1
        sv[:, 1, :] = -1j * s_ * old_0 + c * old_1
    return state


def _optimal_choices(Q, q, c, s):
    """The best feasible choices of sources (more than one if tied), as rows of 0/1."""
    choices, f = feasible_choices(Q, q, c, s)
    return choices[np.isclose(f, f.min(), rtol=1e-9)]


def penalty_landscape(Q, q, c, s, lam):
    """Depth-1 penalty QAOA (uniform start, X mixer) as a function of its angles.

    Returns evaluate(gammas, betas) -> {"cost", "p_optimal"}, each of shape (betas, gammas):
    the mean cost including the penalty, and the chance to sample the best feasible choice.
    gamma multiplies the cost divided by cost_scale, as in training.
    """
    Q_total, q_total, c_total, n_qubits = build_penalty_matrices(Q, q, c, s, lam)
    costs = precompute_costs(Q_total, q_total, c_total, n_qubits)
    scale = cost_scale(Q_total, q_total)
    index = np.arange(2**n_qubits)
    # The best choices with any value of the slack bits, and how many bits every state differs from each
    targets = [int(u @ 2 ** np.arange(len(q))) + (slack << len(q))
               for u in _optimal_choices(Q, q, c, s) for slack in range(2 ** (n_qubits - len(q)))]
    distances = [sum((index ^ target) >> k & 1 for k in range(n_qubits)) for target in targets]
    d = np.arange(n_qubits + 1)

    def waves(betas):
        return np.stack([np.ones(len(betas)), np.cos(2 * betas), np.sin(2 * betas),
                         np.cos(4 * betas), np.sin(4 * betas)], axis=1)

    def evaluate(gammas, betas):
        gammas, betas = np.atleast_1d(gammas), np.atleast_1d(betas)
        # The cost is quadratic, so its mean is exactly a combination of these five waves in beta:
        # five values of beta fix the whole column.
        few = len(betas) <= 5
        simulated = betas if few else np.arange(5) * np.pi / 5
        columns = np.zeros((len(simulated), len(gammas)))
        p_optimal = np.zeros((len(betas), len(gammas)))
        # Amplitude of a target: every differing bit gives -i sin(beta), every equal bit cos(beta)
        flips = np.cos(betas)[:, None] ** (n_qubits - d) * (-1j * np.sin(betas)[:, None]) ** d
        for j, gamma in enumerate(gammas):
            phased = np.exp(-1j * gamma / scale * costs) / np.sqrt(len(costs))
            for i, beta in enumerate(simulated):
                columns[i, j] = np.abs(apply_rx_all(phased.copy(), 2 * beta, n_qubits)) ** 2 @ costs
            for distance in distances:
                sums = (np.bincount(distance, phased.real, n_qubits + 1)
                        + 1j * np.bincount(distance, phased.imag, n_qubits + 1))
                p_optimal[:, j] += np.abs(flips @ sums) ** 2
        cost = columns if few else waves(betas) @ np.linalg.solve(waves(simulated), columns)
        return {"cost": cost, "p_optimal": p_optimal}

    return evaluate


def xy_landscape(Q, q, c, s):
    """Depth-1 XY QAOA (Dicke start, ring XY mixer) as a function of its angles, like penalty_landscape.

    The mixer keeps the number of ones, so only the bitstrings with exactly s ones are simulated.
    """
    padded_Q, padded_q, const, n_qubits = build_bqo_matrices(Q, q, c, s)
    states = list(combinations(range(n_qubits), s))
    index = {on: row for row, on in enumerate(states)}
    bits = np.zeros((len(states), n_qubits))
    for row, on in enumerate(states):
        bits[row, list(on)] = 1
    costs = np.array([original_objective(x, padded_Q, padded_q, const) for x in bits])
    scale = cost_scale(padded_Q, padded_q)
    optimal = np.any([(bits[:, :len(q)] == u).all(axis=1) for u in _optimal_choices(Q, q, c, s)], axis=0)
    # For every gate of build_ring_xy_mixer, in its order, the pairs of states it mixes
    swaps = []
    for a in range(n_qubits):
        b = (a + 1) % n_qubits
        swaps.append(np.array([(row, index[tuple(sorted(set(on) - {a} | {b}))])
                               for on, row in index.items() if a in on and b not in on]).T)

    def evaluate(gammas, betas):
        gammas, betas = np.atleast_1d(gammas), np.atleast_1d(betas)
        phased = np.exp(-1j * np.outer(costs, gammas) / scale) / np.sqrt(len(costs))
        cost, p_optimal = np.zeros((2, len(betas), len(gammas)))
        for i, beta in enumerate(betas):
            psi, cos, sin = phased.copy(), np.cos(2 * beta), -1j * np.sin(2 * beta)
            for one, other in swaps:
                psi[one], psi[other] = cos * psi[one] + sin * psi[other], sin * psi[one] + cos * psi[other]
            probability = np.abs(psi) ** 2
            cost[i], p_optimal[i] = costs @ probability, probability[optimal].sum(axis=0)
        return {"cost": cost, "p_optimal": p_optimal}

    return evaluate


def landscape_points(evaluate, gammas, betas, maps):
    """Angles (gamma, beta) worth marking: start and end of training, and the best points of *maps*.

    Training is training_optimizer on the exact mean cost, from the middle of the random
    starting angles that initial_angles draws.
    """
    no_jitter = SimpleNamespace(uniform=lambda low, high, size: np.full(size, (low + high) / 2))
    start = np.concatenate(initial_angles(1, no_jitter))
    cost = lambda x: evaluate(x[1], x[0])["cost"].item()
    end = training_optimizer().minimize(cost, start[::-1]).x[::-1]  # betas first, as in Qiskit

    def on_map(position):
        row, column = np.unravel_index(position, maps["cost"].shape)
        return gammas[column], betas[row]

    return {"Start of training": tuple(start), "End of training": tuple(end),
            "Lowest cost on the map": on_map(maps["cost"].argmin()),
            "Best chance on the map": on_map(maps["p_optimal"].argmax())}
