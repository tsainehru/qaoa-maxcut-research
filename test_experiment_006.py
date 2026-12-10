"""Independent small-matrix checks for the Experiment 006 simulator."""

import unittest
import numpy as np
from scipy.linalg import expm
from experiment_006 import Circuit, cut_table


def embed(operator, vertex, n):
    result = np.array([[1.0]], dtype=complex)
    for q in reversed(range(n)):
        result = np.kron(result, operator if (q == vertex) else np.eye(2))
    return result


def independent_distribution(graph, angles, depth, rate):
    n = graph["vertices"]
    size = 1 << n
    rho = np.full((size, size), 1 / size, dtype=complex)
    paulis = [np.array([[0, 1], [1, 0]]),
              np.array([[0, -1j], [1j, 0]]),
              np.diag([1, -1])]
    def channel(matrix, vertex, q):
        result = (1 - 3 * q / 4) * matrix
        for operator in paulis:
            full = embed(operator, vertex, n)
            result += q / 4 * full @ matrix @ full.conj().T
        return result
    for gamma, beta in zip(angles[:depth], angles[depth:]):
        for u, v in graph["edges"]:
            z_u = embed(paulis[2], u, n)
            z_v = embed(paulis[2], v, n)
            unitary = expm(-1j * gamma * (np.eye(size) - z_u @ z_v) / 2)
            rho = unitary @ rho @ unitary.conj().T
            rho = channel(channel(rho, u, rate), v, rate)
        for vertex in range(n):
            unitary = expm(-1j * beta * embed(paulis[0], vertex, n))
            rho = unitary @ rho @ unitary.conj().T
            rho = channel(rho, vertex, rate / 10)
    return np.real(np.diag(rho))


class SimulatorChecks(unittest.TestCase):
    def test_independent_kraus_and_matrix_exponentials(self):
        graph = {"vertices": 3, "edges": [(0, 1), (0, 2), (1, 2)]}
        circuit = Circuit(graph)
        angles = np.array([0.31, 0.87, 0.12, 0.43])
        for rate in [0, 0.01, 0.4, 1.0]:
            actual = circuit.probabilities(angles, 2, rate)
            expected = independent_distribution(graph, angles, 2, rate)
            np.testing.assert_allclose(actual, expected, atol=2e-12)

    def test_uniform_readout_identity(self):
        graph = {"vertices": 3, "edges": [(0, 1), (1, 2)]}
        circuit = Circuit(graph)
        probabilities = circuit.probabilities([0.6, 0.2], 1, 0.01)
        for error in [0, 0.03, 0.5]:
            transition = np.array([[1 - error, error], [error, 1 - error]])
            matrix = np.kron(np.kron(transition, transition), transition)
            measured = matrix @ probabilities
            expected = len(graph["edges"]) / 2 + (1 - 2 * error) ** 2 * (
                probabilities @ circuit.cuts - len(graph["edges"]) / 2)
            self.assertAlmostEqual(float(measured @ circuit.cuts), float(expected))

    def test_enumerated_cut_table(self):
        edges = [(0, 1), (0, 2), (2, 3)]
        expected = [sum(((x >> u) & 1) != ((x >> v) & 1) for u, v in edges)
                    for x in range(16)]
        np.testing.assert_array_equal(cut_table(4, edges), expected)


if (__name__ == "__main__"):
    unittest.main()
