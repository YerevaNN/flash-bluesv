# Required Notice: Copyright 2026 YerevaNN (https://yerevann.com)
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Benchmark circuit generators matching BlueQubit's bluesv benchmark suite."""
import numpy as np
import cirq


def build_random_circuit(n: int, depth: int, seed: int = 1234) -> cirq.Circuit:
    """BlueQubit random brickwork circuit: layers of random U3 (PhasedXZ) + alternating CZ."""
    rng = np.random.default_rng(seed)
    qubits = cirq.LineQubit.range(n)
    moments = []
    for d in range(depth):
        ops_1q = [
            cirq.PhasedXZGate(
                x_exponent=float(rng.uniform(-1, 1)),
                z_exponent=float(rng.uniform(-1, 1)),
                axis_phase_exponent=float(rng.uniform(-1, 1)),
            ).on(q)
            for q in qubits
        ]
        moments.append(cirq.Moment(ops_1q))
        start = d % 2
        ops_2q = [cirq.CZ(qubits[i], qubits[i + 1]) for i in range(start, n - 1, 2)]
        moments.append(cirq.Moment(ops_2q))
    return cirq.Circuit(moments)


def build_qft_circuit(n: int) -> cirq.Circuit:
    qubits = cirq.LineQubit.range(n)
    ops = []
    for i in range(n):
        ops.append(cirq.H(qubits[i]))
        for j in range(i + 1, n):
            ops.append(cirq.CZ(qubits[j], qubits[i]) ** (1.0 / (1 << (j - i))))
    return cirq.Circuit(ops)


def build_qaoa_circuit(n: int, p: int = 5, seed: int = 1234) -> cirq.Circuit:
    """QAOA p-layer MaxCut circuit on a random 3-regular-like graph."""
    rng = np.random.default_rng(seed)
    qubits = cirq.LineQubit.range(n)
    edges = [(i, (i + 1) % n) for i in range(n)]
    for i in range(0, n, 2):
        j = int(rng.integers(0, n))
        if j != i and (min(i, j), max(i, j)) not in edges:
            edges.append((min(i, j), max(i, j)))
    gammas = rng.uniform(0.1, 1.0, size=p)
    betas = rng.uniform(0.1, 1.0, size=p)
    ops = [cirq.H(q) for q in qubits]
    for layer in range(p):
        for u, v in edges:
            ops.append(cirq.ZZ(qubits[u], qubits[v]) ** (gammas[layer] / np.pi))
        for q in qubits:
            ops.append(cirq.rx(2.0 * betas[layer]).on(q))
    return cirq.Circuit(ops)


def build_qv_circuit(n: int, depth: int = 10, seed: int = 1234) -> cirq.Circuit:
    """Quantum Volume-style random pairwise SU(4) circuit."""
    rng = np.random.default_rng(seed)
    qubits = cirq.LineQubit.range(n)
    ops = []
    for _ in range(depth):
        perm = rng.permutation(n)
        for i in range(0, n - 1, 2):
            a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
            u, _ = np.linalg.qr(a)
            ops.append(cirq.MatrixGate(u).on(qubits[int(perm[i])], qubits[int(perm[i + 1])]))
    return cirq.Circuit(ops)
