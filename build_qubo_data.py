"""
Build the problem instances from the saved source positions, without MATLAB.

An instance has a target state and n possible Gaussian sources on the uniform 17 x 17
grid over [-1, 1]^2. The sources were placed at random without a saved seed, so their
positions, recovered from Phi in the original files, are kept in
ifiss3.6/QUBO_<k>_sources.csv. The order of the rows is the order of the qubits.

Writes ifiss3.6/QUBO_<k>_corrected.mat if it does not exist. An existing file is never
changed: the script then prints how much it differs from the new data.

Usage: python build_qubo_data.py
"""

import numpy as np
import scipy.io

from correct_qubo_data import DATA_DIR, q1_matrices
from pde_qaoa_helpers import boundary_nodes, load_pde_data

SIDE = 17  # grid nodes per direction


def gaussian(x, y, center):
    return np.exp(-((x - center[0]) ** 2) - (y - center[1]) ** 2)


TARGETS = {
    "QUBO_3": lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y),
    "QUBO_4": lambda x, y: gaussian(x, y, (0.5, 0.5)),
}


def build(name):
    """Phi, M, Kinv and yhat_vec of an instance, as described in load_pde_data."""
    grid = np.linspace(-1, 1, SIDE)
    x, y = np.tile(grid, SIDE), np.repeat(grid, SIDE)
    positions = np.loadtxt(DATA_DIR / f"{name}_sources.csv", delimiter=",", skiprows=1)
    Phi = np.stack([gaussian(x, y, center) for center in positions], axis=1)

    M, K = q1_matrices(SIDE)
    interior = np.flatnonzero(~boundary_nodes(SIDE**2))
    inside = np.ix_(interior, interior)
    Kinv = np.zeros(K.shape)
    Kinv[inside] = np.linalg.inv(K.toarray()[inside])
    return {"Phi": Phi, "M": M, "Kinv": Kinv, "yhat_vec": TARGETS[name](x, y)[:, None]}


def save_or_compare(name, path):
    data = build(name)
    if not path.exists():
        scipy.io.savemat(path, data, do_compression=True)
        print(f"{path.name}: written")
        return
    new = data["Phi"], data["M"].toarray(), data["Kinv"], data["yhat_vec"].squeeze()
    difference = max(np.abs(a - b).max() for a, b in zip(new, load_pde_data(path), strict=True))
    print(f"{path.name}: already there and left unchanged, largest difference {difference:.1e}")


if __name__ == "__main__":
    for name in TARGETS:
        save_or_compare(name, DATA_DIR / f"{name}_corrected.mat")
