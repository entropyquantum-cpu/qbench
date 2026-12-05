"""Benchmark circuits with exact reference values.

Every benchmark is a measurement-free circuit plus a list of Pauli
observables whose ideal expectation values are computed exactly with a
statevector, so any estimate from hardware or a noisy simulator can be
scored against the truth. Pauli labels use Qiskit order (rightmost = qubit 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, Statevector, random_clifford


@dataclass
class Benchmark:
    name: str
    circuit: QuantumCircuit
    observables: List[str]
    exact: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if any(i.operation.name == "measure" for i in self.circuit.data):
            raise ValueError("benchmark circuits must not contain measurements")
        n = self.circuit.num_qubits
        for lab in self.observables:
            if len(lab) != n or set(lab) - set("IXYZ"):
                raise ValueError("bad observable {!r} for {} qubits".format(lab, n))
        if not self.exact:
            self.exact = exact_expectations(self.circuit, self.observables)

    @property
    def num_qubits(self) -> int:
        return self.circuit.num_qubits

    @property
    def num_two_qubit_gates(self) -> int:
        return sum(1 for i in self.circuit.data if len(i.qubits) == 2)


def exact_expectations(circuit: QuantumCircuit, labels: Sequence[str]) -> Dict[str, float]:
    sv = Statevector(circuit)
    return {lab: float(np.real(sv.expectation_value(Pauli(lab)))) for lab in labels}


def _line_pauli(n: int, ops: Dict[int, str]) -> str:
    chars = ["I"] * n
    for q, p in ops.items():
        chars[n - 1 - q] = p
    return "".join(chars)


def ghz(n: int) -> Benchmark:
    """Linear-chain GHZ state. Observables, both exactly +1: X^n, and the Z parity
    over an even number of qubits (Z^n for even n, Z on qubits 0..n-2 for odd n)."""
    if n < 2:
        raise ValueError("n >= 2")
    qc = QuantumCircuit(n, name="ghz{}".format(n))
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    zlab = "Z" * n if n % 2 == 0 else "I" + "Z" * (n - 1)
    return Benchmark("ghz{}".format(n), qc, [zlab, "X" * n])


def mirror(n: int, layers: int = 2, seed: int = 0) -> Benchmark:
    """Random Clifford layers on a line followed by their exact inverse.

    Each layer = random single-qubit Cliffords + CX on alternating
    nearest-neighbour pairs. The ideal state is |0...0>, so every Z_i and the
    full parity Z^n are exactly +1. Errors of all kinds show up as a drop.
    """
    rng = np.random.default_rng(seed)
    fwd = QuantumCircuit(n)
    for layer in range(layers):
        for q in range(n):
            c = random_clifford(1, seed=int(rng.integers(2**31)))
            fwd.compose(c.to_circuit(), [q], inplace=True)
        for q in range(layer % 2, n - 1, 2):
            fwd.cx(q, q + 1)
    qc = QuantumCircuit(n, name="mirror{}".format(n))
    qc.compose(fwd, inplace=True)
    qc.barrier()
    qc.compose(fwd.inverse(), inplace=True)
    obs = [_line_pauli(n, {q: "Z"}) for q in range(n)] + ["Z" * n]
    return Benchmark("mirror{}_l{}_s{}".format(n, layers, seed), qc, obs)


def tfim(n: int, steps: int = 2, J: float = 1.0, h: float = 1.0, dt: float = 0.25) -> Benchmark:
    """First-order Trotter circuit for H = -J sum Z_i Z_{i+1} - h sum X_i on an open chain, from |0...0>.

    The reference values are exact for the Trotter circuit itself (not for
    continuous-time evolution). Observables: every Z_i, every Z_i Z_{i+1}, every X_i.
    """
    qc = QuantumCircuit(n, name="tfim{}".format(n))
    for _ in range(steps):
        for parity in (0, 1):
            for q in range(parity, n - 1, 2):
                # exp(+i J dt Z Z) = RZZ(-2 J dt)
                qc.cx(q, q + 1)
                qc.rz(-2 * J * dt, q + 1)
                qc.cx(q, q + 1)
        for q in range(n):
            qc.rx(-2 * h * dt, q)
    obs = ([_line_pauli(n, {q: "Z"}) for q in range(n)]
           + [_line_pauli(n, {q: "Z", q + 1: "Z"}) for q in range(n - 1)]
           + [_line_pauli(n, {q: "X"}) for q in range(n)])
    return Benchmark("tfim{}_st{}".format(n, steps), qc, obs)


def default_suite(n: int = 6) -> List[Benchmark]:
    return [ghz(n), mirror(n, layers=2, seed=1), tfim(n, steps=2)]
