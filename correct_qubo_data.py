"""
Correct the boundary treatment in the saved problem instances.

square_poissoncontrol.m used to export M and Kinv after replacing their boundary
rows/cols with the identity. That made the states equal Phi on the boundary
instead of 0, and gave each boundary node weight 1 in the objective.

For each QUBO_<k>.mat this script rebuilds the Q1 mass and stiffness matrices on
the uniform [-1, 1]^2 grid, checks that adding the identity rows reproduces the
saved M and Kinv, and writes QUBO_<k>_corrected.mat beside it with
    M    = the unmodified mass matrix
    Kinv = the saved inverse with zero boundary rows/cols (inverse of the interior block)
Phi and yhat_vec are copied unchanged. The original files are not modified.

Usage: python correct_qubo_data.py
"""

from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

from pde_qaoa_helpers import boundary_nodes

DATA_DIR = Path(__file__).resolve().parent / "ifiss3.6"
INSTANCES = ("QUBO_3", "QUBO_4")


def q1_matrices(side):
    """Q1 mass and stiffness matrices on a uniform side x side grid over [-1, 1]^2."""
    h = 2 / (side - 1)
    ends = np.ones(side)
    ends[[0, -1]] = 0.5
    off = np.ones(side - 1)
    m = sp.diags([off, 4 * ends, off], [-1, 0, 1]) * (h / 6)
    k = sp.diags([-off, 2 * ends, -off], [-1, 0, 1]) / h
    return sp.csc_matrix(sp.kron(m, m)), sp.csc_matrix(sp.kron(k, m) + sp.kron(m, k))


def with_identity_boundary(A, bd):
    """Dense copy of A with boundary rows/cols replaced by the identity."""
    A = A.toarray()
    A[bd] = 0
    A[:, bd] = 0
    A[bd, bd] = 1
    return A


def correct(src, dst):
    data = scipy.io.loadmat(src)
    n_nodes = data["Phi"].shape[0]
    bd = boundary_nodes(n_nodes)
    M, K = q1_matrices(int(np.sqrt(n_nodes)))

    err_M = np.abs(with_identity_boundary(M, bd) - data["M"].toarray()).max()
    err_K = np.abs(np.linalg.inv(with_identity_boundary(K, bd)) - data["Kinv"]).max()
    if err_M > 1e-12 or err_K > 1e-12:
        raise ValueError(f"{src}: rebuilt matrices differ from the file (M {err_M:.1e}, Kinv {err_K:.1e})")

    Kinv = data["Kinv"].copy()
    Kinv[bd] = 0
    Kinv[:, bd] = 0
    scipy.io.savemat(
        dst,
        {"Phi": data["Phi"], "M": M, "Kinv": Kinv, "yhat_vec": data["yhat_vec"]},
        do_compression=True,
    )
    print(f"{src.name} -> {dst.name} (rebuild error: M {err_M:.1e}, Kinv {err_K:.1e})")


if __name__ == "__main__":
    for name in INSTANCES:
        correct(DATA_DIR / f"{name}.mat", DATA_DIR / f"{name}_corrected.mat")
