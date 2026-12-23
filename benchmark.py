"""
Track how each fix changes the two QAOA models.

Run once after every fix, then look at results/progress.png:

    python benchmark.py run "2 scoring"      # benchmark the working tree, redraw the figure
    python benchmark.py report               # print the table and redraw, without running

    python benchmark.py run original --ref main --data "ifiss3.6/{instance}.mat"
                                             # benchmark pde_qaoa_helpers.py from another commit

The problem (Q, q, c, lambda, penalty matrices) comes from pde_qaoa_helpers.py, so
fixes there are picked up. Circuits are simulated exactly, without shot or gate noise.
Training copies run_depth_sweep through SETTINGS and initial_point below: change them
when run_depth_sweep changes. Every stage uses the same seeds, so stages can be
compared seed by seed.

Metrics, one row per run in results/benchmark_log.csv:
    feasibility    P(at most s sources on)
    ar_penalized   mean f_opt / f over feasible samples, f including any penalty
    ar_objective   the same with the original objective
    normalized_ar  mean over feasible samples of (f_worst - f) / (f_worst - f_opt),
                   with best and worst taken over feasible choices: 1 best, 0 worst
    p_optimal      P(sampling an optimal choice of sources)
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
METHODS = ("penalty", "xy")
DEPTHS = (1, 3, 5)
SEEDS = range(10)
SETTINGS = {"optimizer": "SPSA", "cvar": 0.25, "init": "uniform[0,2pi]", "cost_scale": 1}

METRICS = ("feasibility", "ar_penalized", "ar_objective", "normalized_ar", "p_optimal")
FIELDS = ("stage", "commit", "date", "settings", "instance", "method", "depth", "seed", "lambda") + METRICS


def initial_point(depth, rng):
    """Starting angles (gammas, then betas), as in run_depth_sweep."""
    return rng.uniform(0, 2 * np.pi, 2 * depth)


# ============================================================
# Exact simulation
# ============================================================

class Model:
    """One QAOA model restricted to the basis states it can reach.

    cost   energy used in training      f      original objective of the sources
    size   number of sources on         start  initial amplitudes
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


class PenaltyModel(Model):
    """Penalty QUBO, uniform start, X mixer."""

    def __init__(self, Q_total, q_total, c_total, Q, q, c):
        self.n_qubits = len(q_total)
        bits = ((np.arange(2**self.n_qubits)[:, None] >> np.arange(self.n_qubits)) & 1).astype(float)
        self.cost = energies(bits, Q_total, q_total, c_total)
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
    from qiskit_optimization.optimizers import SPSA
    from qiskit_optimization.utils import algorithm_globals

    instance, method, depth, seed = job
    model = _problems[instance][1][method]
    algorithm_globals.random_seed = seed
    x0 = initial_point(depth, np.random.default_rng(seed))
    scale = SETTINGS["cost_scale"]
    result = SPSA().minimize(lambda x: model.cvar(x, SETTINGS["cvar"]) / scale, x0)
    return job, score(model, model.probabilities(result.x))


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

    jobs = [(i, m, d, seed) for i in INSTANCES for m in METHODS for d in DEPTHS for seed in SEEDS]
    jobs.sort(key=lambda job: (job[1] != "penalty", -job[2]))  # longest first
    start = time.time()
    with get_context("spawn").Pool(workers, _init_worker, (problems,)) as pool:
        results += pool.imap_unordered(_run, jobs)
    print(f"{len(jobs)} runs in {time.time() - start:.0f}s")

    settings = " ".join(f"{k}={v}" for k, v in SETTINGS.items())
    rows = [
        dict(zip(FIELDS, (stage, commit, date.today().isoformat(), settings, *job, f"{problems[job[0]][0]:.6g}")),
             **{k: f"{v:.6g}" for k, v in scores.items()})
        for job, scores in sorted(results)
    ]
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
        for method in METHODS:
            for depth in DEPTHS:
                cells = ""
                for m in METRICS:
                    clear = k and impact(rows, stages[k - 1], stage, instance, method, depth, m)[1]
                    cells += f"{np.median(values(rows, stage, instance, method, depth, m)):>15.4f}{'*' if clear else ' '}"
                print(f"{stage:<18}{method:<17}{depth:>2} {cells}")


def plot_progress(rows, instance, depth, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    ink, muted, grid, base = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    color = {"penalty": "#257de0", "xy": "#f47230"}
    marker = {"penalty": "o", "xy": "s"}
    panels = [
        ("feasibility", "Feasibility", "share of samples with at most s sources on"),
        ("normalized_ar", "Normalized approximation ratio", "feasible samples: 1 = best choice, 0 = worst"),
        ("p_optimal", "Chance of sampling the optimum", "probability per sample"),
    ]
    stages = list(dict.fromkeys(r["stage"] for r in rows))
    names = [stages[0]] + [
        after + (" †" if problem_changed(rows, before, after, instance) else "")
        for before, after in zip(stages, stages[1:])
    ]
    x = np.arange(len(stages))
    rows_below = max(len(stages) - 1, 1)

    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4 + 0.55 * rows_below), dpi=150, layout="constrained",
                             gridspec_kw={"height_ratios": [3.4, 0.9 + 0.55 * rows_below], "hspace": 0.08})
    fig.suptitle(f"QAOA progress by fix: {instance}, depth {depth}, s = {S}, median and middle half of {len(SEEDS)} seeds",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")

    for col, (metric, title, subtitle) in enumerate(panels):
        top, low = axes[0, col], axes[1, col]
        percent = metric != "normalized_ar"
        for ax in (top, low):
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(base)
            ax.tick_params(length=0)

        # Progress: the level after each fix
        baseline = [guess(rows, stage, instance, metric) for stage in stages]
        top.plot(x, baseline, color=muted, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
        for method, shift in zip(METHODS, (-0.05, 0.05)):
            data = np.array([values(rows, stage, instance, method, depth, metric) for stage in stages])
            lo, mid, hi = np.percentile(data, [25, 50, 75], axis=1)
            top.errorbar(x + shift, mid, yerr=[mid - lo, hi - mid], color=color[method], marker=marker[method],
                         markersize=8, markeredgecolor="white", linewidth=2, elinewidth=1.5, zorder=3)
            top.annotate(f"{100 * mid[-1]:.3g}%" if percent else f"{mid[-1]:.2f}", (x[-1] + shift, mid[-1]), xytext=(10, 0), textcoords="offset points",
                         va="center", color=ink, fontsize=10)
        top.set_title(f"{title}\n", loc="left", fontsize=11, fontweight="bold")
        top.text(0, 1.03, subtitle, transform=top.transAxes, color=muted, fontsize=9)
        top.set_xticks(x, [name.split()[0] + (" †" if "†" in name else "") for name in names])
        top.set_xlabel("issue fixed", fontsize=9)
        top.set_xlim(-0.35, (len(stages) - 1) * 1.12 + 0.3)
        ceiling = 1.05 if metric != "p_optimal" else top.get_ylim()[1]
        top.set_ylim(-0.02 * ceiling, ceiling)
        if percent:
            top.yaxis.set_major_formatter(PercentFormatter(1))
            low.xaxis.set_major_formatter(lambda value, _: f"{100 * value:+g}" if value else "0")
        top.grid(axis="y", color=grid, linewidth=0.8)
        top.set_axisbelow(True)

        # Impact: the change caused by each fix
        low.axvline(0, color=base, linewidth=1)
        for row, (before, after) in enumerate(zip(stages, stages[1:])):
            for method, shift in zip(METHODS, (-0.17, 0.17)):
                change, clear = impact(rows, before, after, instance, method, depth, metric)
                lo, mid, hi = np.percentile(change, [25, 50, 75])
                low.plot([lo, hi], [row + shift] * 2, color=color[method], linewidth=2, alpha=1 if clear else 0.45)
                low.plot(mid, row + shift, marker=marker[method], markersize=9, color=color[method],
                         markerfacecolor=color[method] if clear else "white", markeredgewidth=1.5)
                label = f"{100 * mid:+.2g} pts" if percent else f"{mid:+.2f}"
                if np.abs(change).max() < 1e-9:
                    label = "no change"
                elif not clear:
                    label += ", unclear"
                low.annotate(label, (hi, row + shift), xytext=(9, 0),
                             textcoords="offset points", va="center", fontsize=9, color=ink if clear else muted)
        low.set_ylim(rows_below - 0.5, -0.5)
        low.set_yticks(range(len(stages) - 1), names[1:] if col == 0 else [""] * (len(stages) - 1))
        left, right = low.get_xlim()
        reach = max(abs(left), abs(right))
        low.set_xlim(min(left, -0.15 * reach), right + 0.45 * (right - left))
        low.set_title("Impact of each fix", loc="left", fontsize=10, fontweight="bold")
        unit = " (percentage points)" if percent else ""
        low.set_xlabel(f"change in lead over random guessing{unit}", fontsize=9)
        low.grid(axis="x", color=grid, linewidth=0.8)
        low.set_axisbelow(True)

    handles = [Line2D([], [], color=color[m], marker=marker[m], markersize=8, linewidth=2, label=LABELS[m]) for m in METHODS]
    handles += [
        Line2D([], [], color=muted, linewidth=1.5, linestyle=(0, (4, 3)), label="Random guessing"),
        Line2D([], [], color=muted, marker="o", markersize=8, markerfacecolor="white", linewidth=0,
               label=f"Hollow: unclear, fewer than {CLEAR:.0%} of seeds agree"),
    ]
    if any(name.endswith("†") for name in names):
        handles.append(Line2D([], [], linewidth=0, label="† fix changed the problem itself: not like for like"))
    fig.legend(handles=handles, loc="outside lower left", ncols=5, frameon=False, fontsize=10)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"Figure: {path.relative_to(ROOT)}")


def report(depth):
    rows = read_log()
    if not rows:
        raise SystemExit("Nothing logged yet.")
    for i, instance in enumerate(INSTANCES):
        print_report(rows, instance)
        plot_progress(rows, instance, depth, FIGURE if i == 0 else FIGURE.with_stem(f"progress_{instance}"))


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
