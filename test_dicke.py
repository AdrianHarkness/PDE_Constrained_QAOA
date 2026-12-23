"""The Dicke start state is exact and cheap to prepare. Run with: pytest"""

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Gate
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp, Statevector

import pde_qaoa_helpers as helpers


def weights(n):
    return np.array([bin(i).count("1") for i in range(2**n)])


@pytest.mark.parametrize("n, s", [(n, s) for n in range(1, 8) for s in range(n + 1)] + [(14, 2)])
def test_state_is_exact(n, s):
    expected = (weights(n) == s).astype(float)
    expected /= np.linalg.norm(expected)
    circuit = helpers.prepare_dicke_state(n, s)
    assert isinstance(circuit, QuantumCircuit) and circuit.num_qubits == n
    np.testing.assert_allclose(Statevector(circuit).data, expected, atol=1e-10)


@pytest.mark.parametrize("n, s", [(4, -1), (4, 5)])
def test_impossible_weight_is_rejected(n, s):
    with pytest.raises(ValueError):
        helpers.prepare_dicke_state(n, s)


def test_circuit_is_unitary():
    circuit = helpers.prepare_dicke_state(6, 3)
    assert circuit.num_clbits == circuit.num_ancillas == 0
    assert all(isinstance(step.operation, Gate) for step in circuit.data)


@pytest.mark.parametrize("n", [14, 18])
def test_cnot_count_is_linear(n):
    s = 2
    circuit = helpers.prepare_dicke_state(n, s)
    compiled = transpile(circuit, basis_gates=["u", "cx", "reset"], optimization_level=1, seed_transpiler=0)
    assert compiled.count_ops()["cx"] <= 6 * n * s
    assert "reset" not in compiled.count_ops()


def test_qaoa_layer_keeps_the_weight():
    n, s = 6, 2
    cost = SparsePauliOp.from_sparse_list([("ZZ", [0, 3], 0.7), ("Z", [1], -0.4)], n)
    ansatz = QAOAAnsatz(cost, reps=2, initial_state=helpers.prepare_dicke_state(n, s),
                        mixer_operator=helpers.build_ring_xy_mixer(n))
    probabilities = Statevector(ansatz.assign_parameters([0.3, 0.8, 1.1, 0.5])).probabilities()
    assert probabilities[weights(n) != s].sum() == pytest.approx(0, abs=1e-12)
