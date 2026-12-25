# Solving Discretized PDE-Constrained Optimization Problems with QAOA

This project uses a quantum algorithm, QAOA, to decide which of a set of sources to switch on so that the solution of a partial differential equation (PDE) comes close to a target. It compares two ways of keeping the number of active sources within a limit.

It is a study of methods on small, simulated problems. It does not claim a quantum speedup.

## The problem

There are `n` possible sources, and at most `s = 2` may be on. Each choice of sources produces a field, given by the Poisson equation solved on a grid. For example, the sources could be heaters and the field the resulting temperature. We want the field closest to the target.

Write `u` for the on/off choices, one 0 or 1 per source. The squared distance to the target is then a quadratic function of `u`:

```
minimize   u'Qu + q'u + c     subject to   sum(u) <= s
```

QAOA (Quantum Approximate Optimization Algorithm) prepares a quantum state whose measurements are candidate choices `u`. It alternates two steps: one that applies the cost, and a *mixer* that moves between choices. The number of repetitions is the *depth*. A classical optimizer tunes the angles of these steps so that low-cost choices become more likely.

A choice is *feasible* if it respects the limit of `s` sources. The two methods differ in how they enforce it:

| Method | How the limit is enforced |
|---|---|
| **Penalty** | Breaking the limit adds to the cost. Two extra *slack* qubits turn "at most `s`" into an equation. Uses the standard X mixer, which flips qubits one by one, so infeasible samples remain possible. |
| **XY mixer** | The circuit starts in an equal mix of all bitstrings with exactly `s` ones (a *Dicke state*), and the mixer only moves ones around. Two extra qubits hold unused ones. Without noise, every sample is feasible. |

## Main results

For the main problem, QUBO_4, at depth 3 (medians of 10 seeds, exact simulation without noise):

| | Penalty | XY mixer | Random feasible choice |
|---|---|---|---|
| Feasible samples | 87% | 100% | 100% |
| Normalized approximation ratio | 0.76 | 0.94 | 0.805 |
| Chance of the optimum, per sample | 0.58% | 4.7% | 0.73% |

The normalized ratio averages the quality of the feasible samples: 1 is the best feasible choice, 0 the worst.

- **The XY mixer beats random guessing.** It finds the optimum 6.4 times as often.
- **The penalty method does not, on this problem.** It is below a random feasible choice on both the ratio and the chance of the optimum. On the smaller QUBO_3 it does beat guessing.
- **Noise removes most of this.** With simulated noise of a 20-qubit IBM device, only 1% of penalty samples and 2% of XY samples are feasible (one run each at depth 1, in the notebooks).
- **The problem is small.** QUBO_4 has only 137 feasible choices, and checking them all gives the exact answer.

![Dashboard comparing the penalty method and the XY mixer on QUBO_4](results/progress.png)

*How to read the dashboard: it tracks fixes made to this code. The labels 1, 2, 13, 3b, ... name the fixes in the order they were made, so the rightmost points are the current results. The part "Training on samples" shows what is left when the optimizer sees 10,000 measurements instead of the exact cost.* The same figure for QUBO_3 is [results/progress_QUBO_3.png](results/progress_QUBO_3.png), and all runs are in [results/benchmark_log.csv](results/benchmark_log.csv).

## Notebooks

Start with either of the first two. All four use QUBO_4.

| Notebook | Question | Figures it saves | Run time |
|---|---|---|---|
| [PDE_Penalty.ipynb](PDE_Penalty.ipynb) | How well does the penalty method work, with and without noise? | [Penalty_hamming_and_approx_ratio.png](Penalty_hamming_and_approx_ratio.png) | about 20 min |
| [PDE_XY_Mixer.ipynb](PDE_XY_Mixer.ipynb) | How well does the XY mixer work, with and without noise? | [XY_hamming_and_approx_ratio.png](XY_hamming_and_approx_ratio.png) | about 20 min |
| [PDE_Depth_Sweep.ipynb](PDE_Depth_Sweep.ipynb) | Do deeper circuits help, and what do they cost? Also tests a much larger penalty. | [depth_comparison.png](depth_comparison.png), [tight_penalty_depth_sweep.png](tight_penalty_depth_sweep.png), [naive_penalty_depth_sweep.png](naive_penalty_depth_sweep.png), [xy_mixer_depth_sweep.png](xy_mixer_depth_sweep.png), [resource_estimation.png](resource_estimation.png) | about 12 min |
| [PDE_Landscape.ipynb](PDE_Landscape.ipynb) | At depth 1, how do the cost and the chance of the optimum depend on the two angles? | [qaoa_p1_landscapes.png](qaoa_p1_landscapes.png) | about 15 s |

The depth sweep trains on 10,000 simulated measurements per step, while the table above uses exact probabilities. The sampling noise makes the optimizer stop early, so it is restarted until each training has used about 250 steps. This brings the results close to exact training: at depth 3 the normalized ratios are 0.75 (penalty) and 0.94 (XY mixer), medians of 5 seeds.

## Install and run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run this in the repository folder:

```bash
uv sync
```

This creates `.venv/` with Python 3.11 and the exact package versions from `uv.lock`. MATLAB is not needed.

```bash
uv run jupyter lab    # open the notebooks
uv run pytest         # run the tests, about 45 s
```

The benchmark produces the results table and the dashboard:

```bash
uv run python benchmark.py report            # redraw the dashboards from the log, a few seconds
uv run python benchmark.py run "my change"   # run all benchmarks, about 1 min with 8 processes
```

`run` adds its results to `results/benchmark_log.csv` under the label you give, then redraws both dashboards. Each label can be used once, and `run` needs a git checkout because it records the commit.

## Data

Both problems use a 17 x 17 grid and are ready to use in `ifiss3.6/`:

| Problem | Sources | Target | File to load |
|---|---|---|---|
| **QUBO_4** (main) | 16 | one smooth bump | `QUBO_4_corrected.mat` |
| **QUBO_3** | 12 | a sine pattern | `QUBO_3_corrected.mat` |

- `QUBO_3_sources.csv`, `QUBO_4_sources.csv`: the source positions. They were drawn at random without a saved seed, so these files are what makes the problems reproducible.
- [build_qubo_data.py](build_qubo_data.py): builds the `_corrected.mat` files from those positions, without MATLAB. It never overwrites a file; if one exists, it prints how much it differs.
- `QUBO_3.mat`, `QUBO_4.mat`: the original MATLAB exports, kept for reference. They treat the grid boundary incorrectly, and `load_pde_data` refuses to load them.
- [correct_qubo_data.py](correct_qubo_data.py): makes the `_corrected.mat` files from the originals. It does overwrite them.

> **Warning:** do not use the MATLAB script `ifiss3.6/pde_control/square_poissoncontrol.m` to recreate the data. It draws new random sources, so it makes a different problem, and it overwrites `QUBO_4.mat` in the current MATLAB folder.

## Main files

- [pde_qaoa_helpers.py](pde_qaoa_helpers.py): loading data, building both models, circuits, training, scoring and plots
- [benchmark.py](benchmark.py): the benchmark and the dashboards
- `test_*.py`: the tests
- `results/`: the benchmark log and the dashboards
- `ifiss3.6/`: the IFISS toolbox and the problem data

## Credits

The PDE problems are based on the MATLAB toolbox IFISS, included in `ifiss3.6/` with small changes to its Poisson control scripts (random sources and data export). IFISS is copyright D.J. Silvester, H.C. Elman and A. Ramage; the Poisson control scripts are by J.W. Pearson. It is distributed under the GNU Lesser General Public License, version 2.1 or later (see [ifiss3.6/readme.m](ifiss3.6/readme.m)).

To cite IFISS, its authors ask for:

> David Silvester, Howard Elman and Alison Ramage, Incompressible Flow and Iterative Solver Software (IFISS), version 3.6, http://www.manchester.ac.uk/ifiss/
