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
    - Landscape (statevector simulation)
"""

import copy
import math
import time
import concurrent.futures

import numpy as np
import scipy.io
from scipy.optimize import minimize as scipy_minimize
import matplotlib.pyplot as plt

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
    """Compute tight penalty parameter via continuous relaxation gap."""
    n = q.shape[0]

    def objective(u):
        return u @ Q @ u + q @ u + c

    result = scipy_minimize(objective, np.zeros(n), bounds=[(0, 1)] * n, method="SLSQP")
    if not result.success:
        raise RuntimeError("Relaxed problem did not converge")
    lb = result.fun

    top_s = np.argsort(-result.x)[:s]
    u_feas = np.zeros(n)
    u_feas[top_s] = 1
    ub = u_feas @ Q @ u_feas + q @ u_feas + c
    return ub - lb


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


def setup_noisy_backend():
    """Return (backend, pass_manager, noise_model) from FakeAlmadenV2."""
    noisy_backend = AerSimulator.from_backend(FakeAlmadenV2())
    pm = generate_preset_pass_manager(optimization_level=3, backend=noisy_backend)
    noise_model = noisy_backend.options.noise_model
    return noisy_backend, pm, noise_model


# ============================================================
# Sample Processing & Analysis
# ============================================================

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


def compute_feasibility_prob(samples, s, n_vars=None):
    """P(feasible) = sum of probabilities for feasible samples."""
    feasible = filter_feasible(samples, s, n_vars)
    return sum(samp.probability for samp in feasible)


def compute_conditional_expected_ar(samples, optimal_value, s, n_vars=None):
    """E[approximation ratio | feasible], renormalized by P(feasible).

    Returns (expected_ar, feasibility_prob).
    """
    feasible = [
        samp for samp in filter_feasible(samples, s, n_vars) if samp.fval > 0
    ]
    feas_prob = sum(samp.probability for samp in filter_feasible(samples, s, n_vars))
    if feas_prob == 0:
        return 0.0, 0.0
    exp_ar = sum(
        samp.probability * (optimal_value / samp.fval) for samp in feasible
    ) / feas_prob
    return exp_ar, feas_prob


def check_feasibility_penalty(samples, n_original, s):
    """Check feasibility for penalty QUBO samples (with binary-expansion slack).

    Samples must NOT have been stripped yet (full x including slack bits).
    """
    log_s = int(np.ceil(np.log2(s + 1)))
    total_count = len(samples)
    infeasible = 0
    for samp in samples:
        x = samp.x
        u = x[:n_original]
        v = x[n_original : n_original + log_s]
        weights = np.array([2**j for j in range(log_s)])
        if np.sum(u) + np.dot(weights, v) != s:
            infeasible += 1
    ratio = (total_count - infeasible) / total_count
    print(f"Total: {total_count}, Infeasible: {infeasible}, Feasibility: {ratio:.2f}")
    return ratio


def check_feasibility_hamming(samples, s, n_vars=None):
    """Check feasibility using simple Hamming weight <= s on first n_vars bits."""
    total = len(samples)
    infeasible = sum(
        1 for samp in samples
        if sum(samp.x[:n_vars] if n_vars else samp.x) > s
    )
    ratio = (total - infeasible) / total
    print(f"Total: {total}, Infeasible: {infeasible}, Feasibility: {ratio:.2f}")
    return ratio


def print_feasible_summary(samples, optimal_value, s, label=""):
    """Print best and most-probable feasible sample statistics."""
    feasible = [samp for samp in samples if sum(samp.x) <= s and samp.fval > 0]
    header = f"===={label} (feasible only)===="
    print(header)

    if not feasible:
        print("No feasible samples found.")
        return

    feasible.sort(key=lambda x: x.fval)
    best = feasible[0]
    fmt = [int(xi) for xi in best.x]
    print(f"Best sample: {fmt} with probability {best.probability}")
    print(f"Best value: {best.fval}")
    print(f"Best approx ratio: {optimal_value / best.fval}")
    print()

    feasible.sort(key=lambda x: x.probability, reverse=True)
    mp = feasible[0]
    fmt_mp = [int(xi) for xi in mp.x]
    print(f"Most probable feasible sample: {fmt_mp} with probability {mp.probability}")
    print(f"Most probable feasible value: {mp.fval}")
    print(f"Most probable feasible approx ratio: {optimal_value / mp.fval}")


# ============================================================
# Plotting
# ============================================================

def plot_pde_inputs(Phi, M, Kinv, yhat_vec):
    """2x2 heatmap overview of PDE input matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, mat, title in [
        (axes[0, 0], Phi, "Phi"),
        (axes[0, 1], M, "M"),
        (axes[1, 0], Kinv, "Kinv"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap="viridis")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    im = axes[1, 1].imshow(yhat_vec.reshape(1, -1), aspect="auto", cmap="viridis")
    axes[1, 1].set_title("yhat_vec")
    axes[1, 1].set_yticks([])
    axes[1, 1].set_xlabel("Index")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    fig.suptitle("QUBO Inputs Overview", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_qubo_coefficients(Q, q, c):
    """Heatmaps of Q and q with constant c in the title."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    im_Q = axes[0].imshow(Q, aspect="auto", cmap="plasma")
    axes[0].set_title(f"Q matrix (shape {Q.shape})")
    fig.colorbar(im_Q, ax=axes[0], fraction=0.046, pad=0.04)

    im_q = axes[1].imshow(q.reshape(1, -1), aspect="auto", cmap="plasma")
    axes[1].set_title(f"q vector (shape {q.shape})")
    axes[1].set_yticks([])
    axes[1].set_xlabel("Index")
    fig.colorbar(im_q, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle(f"QUBO Coefficients Overview (c = {float(c):.3g})", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_convergence(noiseless_conv, noisy_conv, title="QAOA Convergence", save_path=None):
    """Overlay noiseless vs noisy convergence traces."""
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.plot(noiseless_conv["evals"], noiseless_conv["values"], label="Noiseless", linewidth=0.8)
    ax.plot(noisy_conv["evals"], noisy_conv["values"], label="Noisy", alpha=0.7, linewidth=0.8)
    ax.set_xlabel("Function Evaluations")
    ax.set_ylabel("Objective Value")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()

    print(f"Noiseless: {len(noiseless_conv['evals'])} evals, "
          f"final = {noiseless_conv['values'][-1]:.4f}")
    print(f"Noisy:     {len(noisy_conv['evals'])} evals, "
          f"final = {noisy_conv['values'][-1]:.4f}")


def plot_approx_ratio_and_hamming(
    samples, noisy_samples, optimal_value, s, save_path=None
):
    """Side-by-side weighted histograms of approximation ratio and Hamming weight.

    Only feasible samples (Hamming weight <= s) are included;
    probabilities are renormalized to condition on feasibility.
    """
    feasible = filter_feasible(samples, s)
    noisy_feasible = filter_feasible(noisy_samples, s)

    fp = sum(samp.probability for samp in feasible)
    nfp = sum(samp.probability for samp in noisy_feasible)

    print(f"Feasibility prob (noiseless): {fp:.4f}, (noisy): {nfp:.4f}")

    probs = [samp.probability / fp for samp in feasible] if fp > 0 else []
    nprobs = [samp.probability / nfp for samp in noisy_feasible] if nfp > 0 else []

    ar = [optimal_value / samp.fval for samp in feasible]
    nar = [optimal_value / samp.fval for samp in noisy_feasible]

    hw = [sum(samp.x) for samp in feasible]
    nhw = [sum(samp.x) for samp in noisy_feasible]

    ratio_bins = np.linspace(0.0, 1.0, 21)
    max_h = max(max(hw, default=0), max(nhw, default=0), s)
    hamming_bins = np.arange(-0.5, max_h + 1.5, 1.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=300)

    ax1.hist(ar, bins=ratio_bins, weights=probs, alpha=0.7, edgecolor="black", label="Noiseless")
    ax1.hist(nar, bins=ratio_bins, weights=nprobs, alpha=0.7, edgecolor="black", label="Noisy")
    ax1.set_xlabel("Approximation Ratio", fontsize=10)
    ax1.set_ylabel("Probability", fontsize=10)
    ax1.set_xlim(0, 1.0)
    ax1.set_xticks(np.linspace(0, 1, 6))
    ax1.legend(loc="upper left", fontsize=9)

    ax2.hist(hw, bins=hamming_bins, weights=probs, alpha=0.7, edgecolor="black", label="Noiseless")
    ax2.hist(nhw, bins=hamming_bins, weights=nprobs, alpha=0.7, edgecolor="black", label="Noisy")
    ax2.vlines(s, ymin=0, ymax=ax2.get_ylim()[1], linestyles="dashed",
               linewidth=1, color="black", label=r"$s$")
    ax2.set_xlabel("Hamming Weight", fontsize=10)
    ax2.set_xlim(-0.5, max_h + 0.5)
    ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax2.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    return fig


def plot_depth_sweep(depths, ar, feas, title="", save_path=None):
    """Dual-panel plot of E[AR] and feasibility probability vs QAOA depth.

    *ar* and *feas* have one row per depth and one column per seed, as run_depth_sweep
    returns them: the line and labels are the median, the band is the min-max range.
    One value per depth also works.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    for ax, values, name, ylabel, marker, color in (
        (axes[0], ar, "Approximation Ratio", "Expected Approximation Ratio", "o-", "tab:blue"),
        (axes[1], feas, "Feasibility Probability", "Feasibility Probability", "s-", "tab:red"),
    ):
        values = np.asarray(values, dtype=float).reshape(len(depths), -1)
        n_seeds = values.shape[1]
        median, low, high = np.median(values, axis=1), values.min(axis=1), values.max(axis=1)

        ax.fill_between(depths, low, high, color=color, alpha=0.2, linewidth=0)
        ax.plot(depths, median, marker, color=color, linewidth=2, markersize=8)
        half_width = 0.05 * np.ptp(depths)  # of a label: it must clear the band on both sides too
        for p, v in zip(depths, median):
            top = np.interp([p - half_width, p, p + half_width], depths, high).max()
            ax.annotate(f"{v:.3f}", (p, top), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=9)
        ax.set_xlabel("QAOA Depth (P)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        spread = f"\nmedian and range of {n_seeds} seeds" if n_seeds > 1 else ""
        ax.set_title(f"{name} vs Depth{spread}")
        ax.set_xticks(depths)
        ax.set_ylim(0, 1.12)  # room for a label above 1
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    return fig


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


def run_depth_sweep(model, depths, optimal_value, Q, q, c, s,
                    model_name="", initial_state=None, mixer=None, seeds=range(5)):
    """Run noiseless QAOA at each depth and seed, computing conditional E[AR] and P(feasible).

    Training minimizes *model* with its cost scaled by scale_cost; samples are scored
    with the original objective (Q, q, c). The seed sets the starting angles and the shots:
    the same arguments give the same results.

    Returns (expected_ars, feas_probs), each of shape (len(depths), len(seeds)).
    """
    expected_ars = np.zeros((len(depths), len(seeds)))
    feas_probs = np.zeros((len(depths), len(seeds)))
    scaled_model = scale_cost(model)

    for i, p in enumerate(depths):
        t0 = time.time()

        backend = AerSimulator()
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend)

        for j, seed in enumerate(seeds):
            qaoa_kwargs = dict(
                sampler=ReseedingSampler(np.random.default_rng([seed, p]), default_shots=10_000),
                optimizer=training_optimizer(),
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
            expected_ars[i, j], feas_probs[i, j] = compute_conditional_expected_ar(
                samples, optimal_value, s)

        elapsed = time.time() - t0
        ar, feas = (f"{np.median(v):.4f} ({v.min():.4f}-{v.max():.4f})"
                    for v in (expected_ars[i], feas_probs[i]))
        print(f"  [{model_name}] P={p}: E[AR]={ar}, Feas={feas} ({elapsed:.1f}s)")

    return expected_ars, feas_probs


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
# Landscape (statevector simulation, no Qiskit needed at runtime)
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


def apply_xy_gate(state, theta, q0, q1, n_qubits):
    """Combined RYY(theta) @ RXX(theta) on qubits (q0, q1).

    Identity on |00>, |11>; rotation by theta in |01> <-> |10> subspace.
    """
    if q0 > q1:
        q0, q1 = q1, q0
    ct, st = np.cos(theta), np.sin(theta)
    sv = state.reshape(2**(n_qubits - q1 - 1), 2, 2**(q1 - q0 - 1), 2, 2**q0)
    old_01, old_10 = sv[:, 0, :, 1, :].copy(), sv[:, 1, :, 0, :].copy()
    sv[:, 0, :, 1, :] = ct * old_01 - 1j * st * old_10
    sv[:, 1, :, 0, :] = -1j * st * old_01 + ct * old_10
    return state


def landscape_penalty(costs, n_qubits, gamma_range, beta_range):
    """P=1 penalty QAOA landscape: |+>^n initial state, product-RX mixer."""
    N = 2**n_qubits
    init = np.full(N, 1.0 / np.sqrt(N), dtype=complex)
    landscape = np.zeros((len(beta_range), len(gamma_range)))

    for i, bv in enumerate(beta_range):
        for j, gv in enumerate(gamma_range):
            state = init * np.exp(-1j * gv * costs)
            state = apply_rx_all(state, 2 * bv, n_qubits)
            landscape[i, j] = np.abs(state) ** 2 @ costs
    return landscape


def landscape_xy_mixer(costs, n_qubits, s, gamma_range, beta_range):
    """P=1 XY-mixer QAOA landscape: weight-s initial state, ring XY mixer."""
    N = 2**n_qubits
    init_index = (1 << s) - 1
    init = np.zeros(N, dtype=complex)
    init[init_index] = 1.0

    edges = [(idx, (idx + 1) % n_qubits) for idx in range(n_qubits)]
    landscape = np.zeros((len(beta_range), len(gamma_range)))

    for i, bv in enumerate(beta_range):
        for j, gv in enumerate(gamma_range):
            state = init * np.exp(-1j * gv * costs)
            for q0, q1 in edges:
                state = apply_xy_gate(state, 2 * bv, q0, q1, n_qubits)
            landscape[i, j] = np.abs(state) ** 2 @ costs
    return landscape
