"""
Track how each fix changes the two QAOA models.

Run once after every fix, then look at the dashboard in results/progress.png:

    python benchmark.py run "2 scoring"      # benchmark the working tree, redraw the figure
    python benchmark.py report               # print the table and redraw, without running

    python benchmark.py run original --ref main --data "ifiss3.6/{instance}.mat"
                                             # benchmark pde_qaoa_helpers.py from another commit

The problem (Q, q, c, lambda, penalty matrices) comes from pde_qaoa_helpers.py, so
fixes there are picked up. Circuits are simulated exactly, without gate noise. The methods
"penalty" and "xy" also train on exact costs; "penalty_sampled" and "xy_sampled" train on
10,000 simulated measurements per cost value, like run_depth_sweep. All are scored exactly.
Training copies run_depth_sweep through SETTINGS below: change it when run_depth_sweep
changes. The starting angles, the optimizer and the cost scaling come from the working
tree, also with --ref. Every stage uses the same seeds, so stages can be compared seed by seed.

Metrics, one row per run in results/benchmark_log.csv:
    feasibility    P(at most s sources on)
    ar_penalized   mean f_opt / f over feasible samples, f including any penalty
    ar_objective   the same with the original objective
    normalized_ar  mean over feasible samples of (f_worst - f) / (f_worst - f_opt),
                   with best and worst taken over feasible choices: 1 best, 0 worst
    p_optimal      P(sampling an optimal choice of sources)
    cnots          CNOTs in the circuit, start state included, if any two qubits can interact
The rows "random" (any bitstring) and "random_feasible" (any allowed choice of
sources) give the values expected from guessing.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")  # parallelism is over runs, not inside them

import argparse
import csv
import importlib.util
import subprocess
import tempfile
import time
from datetime import date
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "results" / "benchmark_log.csv"
FIGURE = ROOT / "results" / "progress.png"

S = 2
INSTANCES = ("QUBO_4", "QUBO_3")  # the first is the main one
METHODS = ("penalty", "xy")  # trained on exact costs
SAMPLED = ("penalty_sampled", "xy_sampled")  # the same circuits, trained on simulated measurements
SHOTS = 10_000  # measurements per cost value, as in run_depth_sweep
DEPTHS = (1, 3, 5)
SEEDS = range(10)
SETTINGS = {"optimizer": "RestartedCOBYLA(rhobeg=0.4,tol=0.04,maxiter=250)", "cvar": 0.25, "init": "ramp[1,-0.6]+-20%", "cost_scale": "rms(J,h)"}

METRICS = ("feasibility", "ar_penalized", "ar_objective", "normalized_ar", "p_optimal")
FIELDS = ("stage", "commit", "date", "settings", "instance", "method", "depth", "seed", "lambda") + METRICS + ("cnots",)


def initial_point(depth, rng):
    """Starting angles as in run_depth_sweep, but gammas first (Qiskit wants betas first)."""
    from pde_qaoa_helpers import initial_angles

    return np.concatenate(initial_angles(depth, rng))


def cost_scale(Q, q):
    """What run_depth_sweep divides the training cost by."""
    from pde_qaoa_helpers import cost_scale

    return cost_scale(Q, q)


# ============================================================
# Exact simulation
# ============================================================

class Model:
    """One QAOA model restricted to the basis states it can reach.

    cost   energy, not scaled           f      original objective of the sources
    size   number of sources on         start  initial amplitudes
    scale  training divides cost by it
    """

    def probabilities(self, angles):
        depth = len(angles) // 2
        psi = self.start.copy()
        for gamma, beta in zip(angles[:depth], angles[depth:]):
            psi = self.mix(psi * np.exp(-1j * gamma * self.cost), beta)
        return np.abs(psi) ** 2

    def cvar(self, angles, alpha):
        """Mean cost of the best alpha fraction of outcomes."""
        p = self.probabilities(angles)[self.order]
        before = np.cumsum(p) - p
        return np.clip(alpha - before, 0, p) @ self.cost[self.order] / alpha

    def sampled_cvar(self, angles, alpha, shots, rng):
        """The same, estimated from *shots* measurements drawn with *rng*."""
        cumulative = np.cumsum(self.probabilities(angles)[self.order])
        measured = np.searchsorted(cumulative, rng.random(shots) * cumulative[-1])  # positions in order of cost
        return self.cost[self.order[np.sort(measured)[: round(alpha * shots)]]].mean()


class PenaltyModel(Model):
    """Penalty QUBO, uniform start, X mixer."""

    def __init__(self, Q_total, q_total, c_total, Q, q, c):
        self.n_qubits = len(q_total)
        bits = ((np.arange(2**self.n_qubits)[:, None] >> np.arange(self.n_qubits)) & 1).astype(float)
        self.cost = energies(bits, Q_total, q_total, c_total)
        self.scale = cost_scale(Q_total, q_total)
        self.f = energies(bits[:, : len(q)], Q, q, c)
        self.size = bits[:, : len(q)].sum(axis=1)
        self.start = np.full(len(bits), len(bits) ** -0.5, dtype=complex)
        self.order = np.argsort(self.cost)

    def mix(self, psi, beta):
        """exp(-i beta X) on every qubit, applied to blocks of up to 6 qubits at once."""
        rx = np.array([[np.cos(beta), -1j * np.sin(beta)], [-1j * np.sin(beta), np.cos(beta)]])
        done = 0
        while done < self.n_qubits:
            width = min(6, self.n_qubits - done)
            block = np.eye(1)
            for _ in range(width):
                block = np.kron(block, rx)
            psi = (block @ psi.reshape(-1, 2**width, 2**done)).ravel()
            done += width
        return psi


class XYModel(Model):
    """Unpenalized cost on n + s qubits, Dicke start, ring XY mixer (build_ring_xy_mixer)."""

    def __init__(self, padded_Q, padded_q, c, Q, q, s):
        self.n_qubits = len(padded_q)
        self.states = list(combinations(range(self.n_qubits), s))
        bits = np.zeros((len(self.states), self.n_qubits))
        for row, on in enumerate(self.states):
            bits[row, list(on)] = 1
        self.cost = energies(bits, padded_Q, padded_q, c)
        self.scale = cost_scale(padded_Q, padded_q)
        self.f = energies(bits[:, : len(q)], Q, q, c)
        self.size = bits[:, : len(q)].sum(axis=1)
        self.start = np.full(len(bits), len(bits) ** -0.5, dtype=complex)
        self.order = np.argsort(self.cost)

        index = {on: row for row, on in enumerate(self.states)}
        self.swaps = []
        for a in range(self.n_qubits):
            b = (a + 1) % self.n_qubits
            pairs = [
                (row, index[tuple(sorted(set(on) - {a} | {b}))])
                for on, row in index.items() if a in on and b not in on
            ]
            self.swaps.append(np.array(pairs).T)

    def mix(self, psi, beta):
        cos, sin = np.cos(2 * beta), -1j * np.sin(2 * beta)
        for i, j in self.swaps:
            psi[i], psi[j] = cos * psi[i] + sin * psi[j], sin * psi[i] + cos * psi[j]
        return psi


def energies(bits, Q, q, c):
    return np.einsum("bi,bi->b", bits @ Q, bits) + bits @ q + float(c)


def score(model, p):
    allowed = model.size <= S
    f, cost, weight = model.f[allowed], model.cost[allowed], p[allowed]
    feasibility = weight.sum()
    weight = weight / feasibility
    best, worst = f.min(), f.max()
    return {
        "feasibility": feasibility,
        "ar_penalized": weight @ (best / cost),
        "ar_objective": weight @ (best / f),
        "normalized_ar": weight @ (worst - f) / (worst - best),
        "p_optimal": feasibility * weight[np.isclose(f, best, rtol=1e-9)].sum(),
    }


# ============================================================
# Circuit cost
# ============================================================

def cost_circuits(helpers, data_path):
    """For each method, the circuits for the start state and for one QAOA layer (None: no CNOTs)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QAOAAnsatz

    Phi, M, Kinv, yd = helpers.load_pde_data(str(data_path))
    Q, q, c = helpers.generate_pde_qubo(M, Kinv, Phi, yd)
    penalty = helpers.build_penalty_qubo(Q, q, c, S, helpers.compute_lambda(Q, q, c, S))
    xy = helpers.build_bqo(Q, q, c, S)
    xy.remove_linear_constraint("hamming_weight")
    n_xy = xy.get_num_vars()

    def layer(problem, **options):
        ansatz = QAOAAnsatz(problem.to_ising()[0], reps=1, **options)
        return ansatz.assign_parameters([0.1] * ansatz.num_parameters)

    return {
        "penalty": (None, layer(penalty)),
        "xy": (helpers.prepare_dicke_state(n_xy, S),
               layer(xy, initial_state=QuantumCircuit(n_xy), mixer_operator=helpers.build_ring_xy_mixer(n_xy))),
    }


def count_cnots(circuit):
    from qiskit import transpile

    if circuit is None:
        return 0
    # Optimizing harder is slow on the hundreds of thousands of gates that "initialize" expands to.
    level = 1 if "initialize" in circuit.count_ops() else 3
    compiled = transpile(circuit, basis_gates=["u", "cx", "reset"], optimization_level=level, seed_transpiler=0)
    return compiled.count_ops().get("cx", 0)


# ============================================================
# Running
# ============================================================

def load_helpers(path):
    spec = importlib.util.spec_from_file_location("benchmarked_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_models(helpers, data_path):
    Phi, M, Kinv, yd = helpers.load_pde_data(str(data_path))
    Q, q, c = helpers.generate_pde_qubo(M, Kinv, Phi, yd)
    lam = helpers.compute_lambda(Q, q, c, S)
    Q_total, q_total, c_total, _ = helpers.build_penalty_matrices(Q, q, c, S, lam)
    padded_Q, padded_q, c_xy, _ = helpers.build_bqo_matrices(Q, q, c, S)
    return lam, {
        "penalty": PenaltyModel(Q_total, q_total, c_total, Q, q, c),
        "xy": XYModel(padded_Q, padded_q, c_xy, Q, q, S),
    }


_problems = {}


def _init_worker(problems):
    _problems.update(problems)


def _run(job):
    """Train on cost / scale, which is the same as using gamma / scale on the original cost."""
    from pde_qaoa_helpers import depth_sweep_optimizer

    instance, method, depth, seed = job
    model = _problems[instance][1][method.removesuffix("_sampled")]
    if method in SAMPLED:
        rng = np.random.default_rng([seed, depth])  # goes on from one evaluation to the next: fresh samples each time
        cost = lambda angles: model.sampled_cvar(angles, SETTINGS["cvar"], SHOTS, rng)
    else:
        cost = lambda angles: model.cvar(angles, SETTINGS["cvar"])
    x0 = initial_point(depth, np.random.default_rng(seed))
    to_physical = np.repeat([1 / model.scale, 1], depth)  # gammas, betas
    result = depth_sweep_optimizer().minimize(lambda x: cost(x * to_physical) / model.scale, x0)
    return job, score(model, model.probabilities(result.x * to_physical))


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def run_stage(stage, ref, data_pattern, workers):
    if any(row["stage"] == stage for row in read_log()):
        raise SystemExit(f"Stage '{stage}' is already in {LOG.name}. Use another name, or delete its rows first.")

    with tempfile.TemporaryDirectory() as tmp:
        source = ROOT
        if ref:
            source = Path(tmp)
            for name in ["pde_qaoa_helpers.py"] + [data_pattern.format(instance=i) for i in INSTANCES]:
                (source / name).parent.mkdir(parents=True, exist_ok=True)
                (source / name).write_bytes(git("show", f"{ref}:{name}"))
            commit = git("rev-parse", "--short", ref).decode().strip()
        else:
            commit = git("describe", "--always", "--dirty=+uncommitted").decode().strip()
        helpers = load_helpers(source / "pde_qaoa_helpers.py")
        problems = {i: build_models(helpers, source / data_pattern.format(instance=i)) for i in INSTANCES}
        circuits = {(i, m): pair for i in INSTANCES
                    for m, pair in cost_circuits(helpers, source / data_pattern.format(instance=i)).items()}

    results = []
    for instance, (_, models) in problems.items():
        for method, model in models.items():
            uniform = np.full(len(model.f), 1 / len(model.f))
            if method == "penalty":
                results.append(((instance, "random", 0, 0), score(model, uniform)))
                # Each allowed choice of sources, once: the original objective with no slack bits.
                keep = (model.size <= S) & (np.arange(len(model.f)) < 2 ** (model.n_qubits - 2))
                p = keep / keep.sum()
                guess = score(model, p)
                guess["ar_penalized"] = guess["ar_objective"]
                results.append(((instance, "random_feasible", 0, 0), guess))

    jobs = [(i, m, d, seed) for i in INSTANCES for m in METHODS + SAMPLED for d in DEPTHS for seed in SEEDS]
    jobs.sort(key=lambda job: (not job[1].startswith("penalty"), -job[2]))  # longest first
    start = time.time()
    with get_context("spawn").Pool(workers, _init_worker, (problems,)) as pool:
        counting = {key: pool.map_async(count_cnots, pair) for key, pair in circuits.items()}
        results += pool.imap_unordered(_run, jobs)
        cnots = {key: counts.get() for key, counts in counting.items()}  # start state, one layer
    print(f"{len(jobs)} runs in {time.time() - start:.0f}s")

    settings = " ".join(f"{k}={v}" for k, v in SETTINGS.items())
    rows = []
    for job, scores in sorted(results):
        instance, method, depth, _ = job
        used = settings + f" shots={SHOTS}" if method in SAMPLED else settings
        start_cnots, layer_cnots = cnots.get((instance, method.removesuffix("_sampled")), (None, None))
        rows.append(dict(zip(FIELDS, (stage, commit, date.today().isoformat(), used, *job, f"{problems[instance][0]:.6g}")),
                         **{k: f"{v:.6g}" for k, v in scores.items()},
                         cnots="" if start_cnots is None else start_cnots + depth * layer_cnots))
    LOG.parent.mkdir(exist_ok=True)
    is_new = not LOG.exists()
    with LOG.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Reporting
# ============================================================

LABELS = {"penalty": "Penalty", "xy": "XY mixer"}
COLORS = {"penalty": "#257de0", "xy": "#f47230"}
MARKERS = {"penalty": "o", "xy": "s"}
INK, MUTED, GRID, BASE, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f2f2f2"
VERDICTS = {"better": "#cfead0", "worse": "#f8d3cf"}
CLEAR = 0.9  # share of seeds that must move the same way for an effect to count as clear


def read_log():
    if not LOG.exists():
        return []
    with LOG.open(newline="") as handle:
        return list(csv.DictReader(handle))


def values(rows, stage, instance, method, depth, metric):
    """Metric values ordered by seed."""
    picked = [r for r in rows if (r["stage"], r["instance"], r["method"], int(r["depth"])) == (stage, instance, method, depth)]
    return np.array([float(r[metric]) for r in sorted(picked, key=lambda r: int(r["seed"]))])


def guess(rows, stage, instance, metric):
    """What guessing gives: any bitstring for feasibility, any allowed choice otherwise."""
    method = "random" if metric == "feasibility" else "random_feasible"
    return values(rows, stage, instance, method, 0, metric)[0]


def impact(rows, before, after, instance, method, depth, metric):
    """Per-seed change in (metric - guessing) between two stages, and whether it is clear."""
    change = (
        values(rows, after, instance, method, depth, metric) - guess(rows, after, instance, metric)
        - values(rows, before, instance, method, depth, metric) + guess(rows, before, instance, metric)
    )
    same_way = max((change > 1e-9).mean(), (change < -1e-9).mean())
    return change, same_way >= CLEAR


def problem_changed(rows, before, after, instance):
    """True if guessing itself scores differently, so the two stages solve different problems."""
    return not np.isclose(guess(rows, before, instance, "ar_objective"), guess(rows, after, instance, "ar_objective"), rtol=1e-3)


def print_report(rows, instance):
    stages = list(dict.fromkeys(r["stage"] for r in rows))
    print(f"\n{instance}: median over seeds (* = clear change from the previous stage, relative to guessing)")
    print(f"{'stage':<18}{'method':<17}{'p':>2} " + "".join(f"{m:>16}" for m in METRICS))
    for k, stage in enumerate(stages):
        for method in ("random", "random_feasible"):
            cells = "".join(f"{values(rows, stage, instance, method, 0, m)[0]:>15.4f} " for m in METRICS)
            print(f"{stage:<18}{method:<17}{'-':>2} {cells}")
        for method in METHODS + SAMPLED:
            if not len(values(rows, stage, instance, method, DEPTHS[0], METRICS[0])):
                continue  # training on samples is logged from stage 19 on
            compare = k and len(values(rows, stages[k - 1], instance, method, DEPTHS[0], METRICS[0]))
            for depth in DEPTHS:
                cells = ""
                for m in METRICS:
                    clear = compare and impact(rows, stages[k - 1], stage, instance, method, depth, m)[1]
                    cells += f"{np.median(values(rows, stage, instance, method, depth, m)):>15.4f}{'*' if clear else ' '}"
                print(f"{stage:<18}{method:<17}{depth:>2} {cells}")


def number(stage):
    """ "2 scoring" -> "2" """
    return stage.split()[0]


def as_percent(share):
    return f"{100 * share:.0f}%" if share >= 0.1 else f"{100 * share:.2g}%"


def against_guessing(odds):
    return f"{odds:.1f}× as often as" if odds >= 1 else f"{1 / odds:.2g}× less often than" if odds > 0 else "never, unlike"


def frontier(points):
    """The points that no other point matches or beats on both values (higher is better), by rising first value."""
    best, kept = -np.inf, []
    for a, b in sorted(set(points), reverse=True):
        if b > best:
            kept.append((a, b))
            best = b
    return kept[::-1]


def effect(rows, before, after, instance, method, depth, metric):
    """What a fix did to one metric, in words, and whether that is "better", "worse" or "" (no clear change)."""
    if metric == "cnots":
        change = values(rows, after, instance, method, depth, metric) - values(rows, before, instance, method, depth, metric)
        clear, good, text = True, change[0] < 0, f"{change[0]:+,.0f}"
    else:
        change, clear = impact(rows, before, after, instance, method, depth, metric)
        middle = np.median(change)
        digits = "+.2f" if abs(middle) >= 0.005 else "+.1g"
        good, text = middle > 0, f"{middle:{digits}}" if metric == "normalized_ar" else f"{100 * middle:+.2g} pts"
    if np.abs(change).max() < 1e-9:
        return "no change", ""
    if not clear:
        return f"unclear ({text.replace('-', '−')})", ""
    verdict = "better" if good else "worse"
    return f"{verdict} {text.replace('-', '−')}", verdict


def plot_dashboard(rows, instance, depth, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.patheffects import withStroke
    from matplotlib.ticker import FuncFormatter, PercentFormatter
    from matplotlib.transforms import Bbox

    stages = list(dict.fromkeys(r["stage"] for r in rows))
    latest = stages[-1]
    fixes = list(zip(stages, stages[1:]))
    # Runs of consecutive stages that solve the same problem; only these can be compared directly.
    runs = [[0]]
    for k, (before, after) in enumerate(fixes, start=1):
        if problem_changed(rows, before, after, instance):
            runs.append([])
        runs[-1].append(k)
    current = [stages[k] for k in runs[-1]]
    halo = [withStroke(linewidth=3, foreground="white")]
    dashes = (0, (4, 3))

    def middle(stage, method, metric):
        return float(np.median(values(rows, stage, instance, method, depth, metric)))

    def style(ax, title, subtitle):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(BASE)
        ax.tick_params(length=0, which="both")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{title}\n", loc="left", fontsize=12, fontweight="bold")
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5).set_in_layout(False)

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    table_height = 0.95 + 0.34 * len(fixes)
    fig = plt.figure(figsize=(14, 14 + table_height), dpi=130, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.16, h_pad=0.06)
    head, top, mid, samples, low, foot = fig.subfigures(6, 1, height_ratios=[1.15, 4.5, 4.8, 3, table_height, 0.45])

    # Where things stand
    head.text(0.012, 0.93, f"QAOA progress after fix {latest.replace(' ', ' (', 1)})" if fixes else "QAOA progress: starting point",
              fontsize=18, fontweight="bold", va="top")
    for row, method in enumerate(METHODS):
        odds = middle(latest, method, "p_optimal") / guess(rows, latest, instance, "p_optimal")
        y = 0.45 - 0.27 * row
        head.add_artist(Line2D([0.018], [y], color=COLORS[method], marker=MARKERS[method], markersize=10))
        head.text(0.03, y, LABELS[method], fontsize=12.5, fontweight="bold", va="center")
        head.text(0.105, y, f"{as_percent(middle(latest, method, 'feasibility'))} of samples are feasible.  Finds the optimum "
                  f"{against_guessing(odds)} random guessing.  Needs {middle(latest, method, 'cnots'):,.0f} CNOTs.",
                  fontsize=12.5, va="center")
    head.text(0.988, 0.9, f"{instance}, at most {S} sources, depth {depth}\nmedian of {len(SEEDS)} seeds, noiseless, trained on exact costs",
              fontsize=9.5, color=MUTED, ha="right", va="top")

    # Progress: each metric after each fix
    x = np.arange(len(stages))
    panels = [
        ("feasibility", "Feasibility", "samples within the source limit"),
        ("normalized_ar", "Approximation ratio (normalized)", "feasible samples: 1 = best choice, 0 = worst"),
        ("p_optimal", "Chance of the optimum", "probability per sample"),
    ]
    for ax, (metric, title, subtitle) in zip(top.subplots(1, 3), panels):
        percent = metric != "normalized_ar"
        style(ax, title, subtitle + "; higher is better")
        level = np.array([guess(rows, stage, instance, metric) for stage in stages])
        ax.set_xlim(-0.5, len(stages) - 0.5 + 0.12 * len(stages))
        for run in runs:
            edges = [run[0] - 0.5, *run, run[-1] + 0.5 if run is not runs[-1] else ax.get_xlim()[1]]
            heights = np.r_[level[run[0]], level[run], level[run[-1]]]
            ax.fill_between(edges, heights, color=SHADE, linewidth=0, zorder=0)
            ax.plot(edges, heights, color=MUTED, linewidth=1.3, linestyle=dashes, zorder=1)
        ends = []
        for method, shift in zip(METHODS, (-0.04, 0.04)):
            data = np.array([values(rows, stage, instance, method, depth, metric) for stage in stages])
            lo, mid_, hi = np.percentile(data, [25, 50, 75], axis=1)
            for run in runs:
                now = run is runs[-1]
                ax.errorbar(x[run] + shift, mid_[run], yerr=[(mid_ - lo)[run], (hi - mid_)[run]], color=COLORS[method],
                            marker=MARKERS[method], markersize=9, markeredgecolor="white", linewidth=2.2,
                            elinewidth=1.3, alpha=1 if now else 0.4, zorder=3)
            ends.append(mid_[-1])
        for run in runs[1:]:
            ax.axvline(run[0] - 0.5, color=BASE, linewidth=1)
        ceiling = 1.08 if metric != "p_optimal" else 1.1 * ax.get_ylim()[1]
        ax.set_ylim(0 if metric == "p_optimal" else -0.02, ceiling)
        apart = max(0, 0.055 - abs(ends[0] - ends[1]) / np.ptp(ax.get_ylim())) / 2  # keep the two labels from touching
        for end in ends:
            move = apart * np.ptp(ax.get_ylim()) * (1 if end == max(ends) else -1)
            ax.annotate(as_percent(end) if percent else f"{end:.2f}", (x[-1] + 0.04, end + move), xytext=(10, 0),
                        textcoords="offset points", va="center", fontsize=12, fontweight="bold", path_effects=halo, zorder=5)
        if len(runs) > 1:
            ax.text(0.012, 0.63, "wrong problem", transform=ax.transAxes, rotation=90, fontsize=9, color=MUTED, va="center")
        ax.set_xticks(x, [s.replace(" ", "\n", 1) for s in stages] if len(stages) <= 4 else ["start", *map(number, stages[1:])])
        ax.tick_params(axis="x", labelsize=10)
        if percent:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))

    # Trade-offs: two metrics at a time, one point per fix
    left, right = mid.subplots(1, 2)
    note = "" if len(current) == len(stages) else f"; stages before fix {number(current[0])} solved another problem and are left out"
    style(left, "Pareto view: feasibility and approximation ratio", "best is top right" + note)
    style(right, "Pareto view: chance of the optimum and circuit cost", "best is top left: likely to succeed with a small circuit")
    trade_offs = [(left, "feasibility", "normalized_ar", 1), (right, "cnots", "p_optimal", -1)]
    left.set_xlim(-0.02, 1.08)
    right.set_xscale("log")
    costs = [middle(s, m, "cnots") for s in current for m in METHODS]
    right.set_xlim(min(costs) / 2, max(costs) * 4)
    captions = {}
    for ax, metric_x, metric_y, direction in trade_offs:
        paths = {m: [(middle(s, m, metric_x), middle(s, m, metric_y)) for s in current] for m in METHODS}
        level = guess(rows, latest, instance, metric_y)
        ax.set_ylim(0, 1.05 if metric_y == "normalized_ar" else 1.25 * max(level, *(y for p in paths.values() for _, y in p)))
        ax.axhspan(0, level, color=SHADE, linewidth=0, zorder=0)
        ax.axhline(level, color=MUTED, linewidth=1.3, linestyle=dashes, zorder=1)
        captions[ax] = ax.annotate("worse than random guessing", (0.5, level), xycoords=ax.get_yaxis_transform(), xytext=(0, -6),
                    textcoords="offset points", fontsize=9.5, color=MUTED, va="top", ha="center", zorder=2)
        for k, stage in enumerate(current):
            edge = [(direction * a, b) for a, b in frontier([(direction * paths[m][k][0], paths[m][k][1]) for m in METHODS])]
            edge.sort(key=lambda point: -direction * point[0])  # from the best first value to the worst
            now = stage == latest
            # Everything on the far side of this staircase is beaten by one of the points.
            corners = [(edge[0][0], 0)]
            for (a, b), following in zip(edge, edge[1:] + [None]):
                corners += [(a, b), (following[0], b) if following else (ax.get_xlim()[0 if direction > 0 else 1], b)]
            ax.plot(*zip(*corners), color=INK if now else BASE, linewidth=1.6 if now else 1, zorder=2.5 if now else 2.2)
    fig.canvas.draw()  # settles the layout, which decides which points and labels overlap
    for ax, metric_x, metric_y, direction in trade_offs:
        names = []
        for method in METHODS:
            points = [(middle(s, method, metric_x), middle(s, method, metric_y)) for s in current]
            clusters = []
            for stage, point in zip(current, points):
                pixel = ax.transData.transform(point)
                if clusters and np.hypot(*(pixel - clusters[-1][0])) < 22:
                    clusters[-1][2].append(number(stage))
                else:
                    clusters.append((pixel, point, [number(stage)]))
                now = stage == latest
                ax.plot(*point, marker=MARKERS[method], markersize=13 if now else 8, color=COLORS[method],
                        alpha=1 if now else 0.45, markeredgecolor="white", zorder=5 if now else 4, clip_on=False)
            for (_, a, _), (_, b, _) in zip(clusters, clusters[1:]):
                ax.annotate("", b, a, zorder=3, arrowprops={"arrowstyle": "->", "color": COLORS[method], "alpha": 0.6,
                                                            "linewidth": 1.8, "shrinkA": 7, "shrinkB": 9})
            names += [(now, point, members) for _, point, members in clusters for now in [members is clusters[-1][2]]]
        # Latest names first; each takes the first position clear of the names and points already there.
        taken = [Bbox.from_bounds(*(ax.transData.transform(point) - 8), 16, 16) for _, point, _ in names]
        taken.append(captions[ax].get_window_extent())
        frame = ax.get_window_extent()
        for now, point, members in sorted(names, key=lambda name: not name[0]):
            listed = members if len(members) < 5 else [*members[:2], "…", members[-1]]
            text = ("fix " if len(members) == 1 else "fixes ") + ", ".join(listed)
            label = ax.annotate(text.replace("fix original", "original"), point, xytext=(11, 14), textcoords="offset points", fontsize=10,
                                fontweight="bold" if now else "normal", path_effects=halo, zorder=6, va="center")
            for dx, dy in [(11, 14), (-11, 14), (11, -14), (-11, -14), (14, 0), (-14, 0), (11, 28), (-11, 28), (11, -28), (-11, -28)]:
                label.set(position=(dx, dy), ha="left" if dx > 0 else "right")
                box = label.get_window_extent()
                if not box.count_overlaps(taken) and frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0:
                    break
            taken.append(box)
    left.set_xlabel("feasibility")
    left.set_ylabel("approximation ratio (normalized)")
    left.xaxis.set_major_formatter(PercentFormatter(1))
    right.set_xlabel("CNOTs in the circuit, start state included (each gridline is 10× more)")
    right.set_ylabel("chance of the optimum")
    right.grid(axis="x", color=GRID, linewidth=0.8)
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    right.xaxis.set_minor_formatter("")
    right.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))

    # Training on samples: the first stage that logged it, and now
    logged = [s for s in stages if len(values(rows, s, instance, SAMPLED[0], depth, "p_optimal"))]
    shown = [(m, s) for m in METHODS for s in dict.fromkeys([logged[0], latest])]
    axes = samples.subplots(1, 2, sharey=True)
    since = f", before fix {number(logged[1])} and now" if len(logged) > 1 else ""
    samples.suptitle(f"Training on samples{since}", x=0.012, ha="left", fontsize=12, fontweight="bold")
    subtitles = {"normalized_ar": "approximation ratio (normalized)", "p_optimal": "chance of the optimum"}
    for ax, (metric, subtitle) in zip(axes, subtitles.items()):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(BASE)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        level = guess(rows, latest, instance, metric)
        ax.axvspan(0, level, color=SHADE, linewidth=0, zorder=0)
        ax.axvline(level, color=MUTED, linewidth=1.3, linestyle=dashes, zorder=1)
        highest = level
        for y, (method, stage) in enumerate(shown):
            lo, mid_, hi = np.percentile(values(rows, stage, instance, f"{method}_sampled", depth, metric), [25, 50, 75])
            now = stage == latest
            ax.errorbar(mid_, y, xerr=[[mid_ - lo], [hi - mid_]], color=COLORS[method], marker=MARKERS[method], alpha=1 if now else 0.45,
                        markersize=11 if now else 8, markeredgecolor="white", elinewidth=1.3, zorder=3)
            ax.annotate(as_percent(mid_) if metric == "p_optimal" else f"{mid_:.2f}", (1.01, y),
                        xycoords=ax.get_yaxis_transform(), va="center", fontsize=11, fontweight="bold" if now else "normal")
            highest = max(highest, hi)
        ax.set_xlim(0, 1.06 * highest)
        ax.set_ylim(len(shown) - 0.4, -0.6)
        ax.set_yticks(range(len(shown)), [f"{LABELS[m]}, {'now' if s == latest else 'before'}" for m, s in shown])
        ax.set_xlabel(subtitle)
    axes[0].set_title(f"each cost value comes from {SHOTS:,} measurements, as in the depth sweep notebook; further right is better",
                      loc="left", fontsize=9.5, color=MUTED)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))

    # What each fix did
    ax = low.subplots()
    ax.axis("off")
    ax.set_title("What each fix did", loc="left", fontsize=12, fontweight="bold")
    columns = [(metric, method) for metric in ("feasibility", "normalized_ar", "p_optimal", "cnots") for method in METHODS]
    names = {"feasibility": "Feasibility", "normalized_ar": "Approximation ratio", "p_optimal": "Chance of optimum", "cnots": "CNOTs"}
    start, width = 0.15, 0.85 / len(columns)
    ax.set_xlim(0, 1)
    ax.set_ylim(len(fixes) + 1.5, 0)
    for col, (metric, method) in enumerate(columns):
        if col % 2 == 0:
            ax.text(start + (col + 1) * width, 0.4, names[metric], ha="center", va="center", fontweight="bold")
        ax.text(start + (col + 0.5) * width, 1.05, LABELS[method], ha="center", va="center", color=MUTED, fontsize=9.5)
    for row, (before, after) in enumerate(fixes):
        y = row + 1.5
        new_problem = problem_changed(rows, before, after, instance)
        ax.text(0, y + 0.5, after + (" *" if new_problem else ""), va="center", fontweight="bold" if after == latest else "normal")
        for col, (metric, method) in enumerate(columns):
            text, verdict = effect(rows, before, after, instance, method, depth, metric)
            if new_problem and verdict:
                text, verdict = text.split(" ", 1)[1], ""
            ax.add_patch(plt.Rectangle((start + col * width + 0.002, y + 0.05), width - 0.004, 0.9, linewidth=0,
                                       color=VERDICTS.get(verdict, "#f6f6f6")))
            ax.text(start + (col + 0.5) * width, y + 0.5, text, ha="center", va="center", fontsize=9.5,
                    color=INK if verdict else MUTED)

    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], markersize=9, linewidth=2, label=LABELS[m]) for m in METHODS]
    handles += [
        Line2D([], [], color=MUTED, linewidth=1.3, linestyle=dashes, label="Random guessing"),
        Line2D([], [], color=INK, linewidth=1.6, label="Pareto frontier now (grey: earlier)"),
        Patch(color=VERDICTS["better"], label="Better"), Patch(color=VERDICTS["worse"], label="Worse"),
    ]
    foot.legend(handles=handles, loc="upper left", ncols=6, frameon=False, fontsize=10, borderaxespad=0)
    if len(runs) > 1:
        foot.text(0.012, 0.0, "* This fix corrected the problem being solved, so its row compares leads over random guessing and is not scored.",
                  fontsize=9, color=MUTED, va="bottom")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"Figure: {os.path.relpath(path, ROOT)}")


def report(depth):
    rows = read_log()
    if not rows:
        raise SystemExit("Nothing logged yet.")
    for i, instance in enumerate(INSTANCES):
        print_report(rows, instance)
        plot_dashboard(rows, instance, depth, FIGURE if i == 0 else FIGURE.with_stem(f"progress_{instance}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--depth", type=int, choices=DEPTHS, default=3, help="QAOA depth shown in the figure")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="benchmark one stage, then report")
    run.add_argument("stage", help='label such as "2 scoring"')
    run.add_argument("--ref", help="take pde_qaoa_helpers.py and the data from this commit")
    run.add_argument("--data", default="ifiss3.6/{instance}_corrected.mat", help="data file pattern")
    run.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    commands.add_parser("report", help="print the table and redraw the figures")
    args = parser.parse_args()
    if args.command == "run":
        run_stage(args.stage, args.ref, args.data, args.workers)
    report(args.depth)


if __name__ == "__main__":
    main()
