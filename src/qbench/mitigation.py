"""Minimal readout correction, Pauli measurement, gate folding and extrapolation.

qbench used to import these from a separate package. Since 0.2.0 they live
here so that qbench installs and runs on its own (numpy + qiskit only).

Bit convention (Qiskit's): in a bitstring key the RIGHTMOST character is
classical bit 0, and a Pauli label's rightmost character acts on qubit 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, qasm2, transpile

TWO_QUBIT_GATES = ("cx", "cz", "ecr", "swap", "rzz", "cp", "crz", "iswap")
# every gate here is defined in the original qelib1.inc
QASM_BASIS = ["u3", "rz", "rx", "ry", "h", "x", "s", "sdg", "cx", "cz", "id"]


# ---------------------------------------------------------------- counts
def normalize_counts(counts: Mapping[str, float], num_bits: int | None = None) -> Dict[str, float]:
    """Plain '0'/'1' keys of equal length (spaces between registers removed).

    Keys are left-padded with zeros to num_bits (default: the longest key).
    """
    keys = [str(k).replace(" ", "") for k in counts]
    if not keys:
        raise ValueError("empty counts")
    n = max(len(k) for k in keys)
    if num_bits is not None:
        if num_bits < n:
            raise ValueError("a count key is longer than num_bits={}".format(num_bits))
        n = num_bits
    out: Dict[str, float] = {}
    for k, v in zip(keys, counts.values()):
        if set(k) - {"0", "1"}:
            raise ValueError("count key {!r} is not a bitstring".format(k))
        k = k.zfill(n)
        out[k] = out.get(k, 0) + v
    return out


def marginal_counts(counts: Mapping[str, float], bits: Sequence[int]) -> Dict[str, float]:
    """Marginalise onto classical bits; the result key has bits[0] rightmost."""
    counts = normalize_counts(counts)
    out: Dict[str, float] = {}
    for k, v in counts.items():
        n = len(k)
        sub = "".join(k[n - 1 - b] for b in reversed(list(bits)))
        out[sub] = out.get(sub, 0) + v
    return out


def parity_expectation(counts: Mapping[str, float], bits: Iterable[int] | None = None) -> Tuple[float, float]:
    """<Z_b1 Z_b2 ...> from counts, with its binomial standard error."""
    counts = normalize_counts(counts)
    n = len(next(iter(counts)))
    bits = list(range(n)) if bits is None else list(bits)
    s = tot = 0.0
    for k, v in counts.items():
        ones = sum(k[n - 1 - b] == "1" for b in bits)
        s += -v if ones % 2 else v
        tot += v
    if tot == 0:
        raise ValueError("counts sum to zero")
    e = s / tot
    nshots = sum(abs(v) for v in counts.values())
    return float(e), float(math.sqrt(max(0.0, 1.0 - min(1.0, e * e)) / nshots))


# ---------------------------------------------------------------- Pauli
def _check_label(label: str, n: int | None = None) -> str:
    label = label.upper()
    if set(label) - set("IXYZ"):
        raise ValueError("invalid Pauli label {!r}".format(label))
    if n is not None and len(label) != n:
        raise ValueError("label length {} != number of qubits {}".format(len(label), n))
    return label


def support(label: str) -> List[int]:
    n = len(label)
    return [q for q in range(n) if label[n - 1 - q] != "I"]


def pauli_expectation(counts: Mapping[str, float], label: str) -> Tuple[float, float]:
    """Expectation of a Pauli label from counts measured in a compatible basis."""
    s = support(_check_label(label))
    return (1.0, 0.0) if not s else parity_expectation(counts, s)


def group_qubitwise_commuting(labels: Sequence[str]) -> Dict[str, List[str]]:
    """Greedy grouping into qubit-wise commuting sets: {basis: [labels]} (unused slots -> 'Z')."""
    groups: List[Tuple[str, List[str]]] = []
    for lab in labels:
        lab = _check_label(lab)
        for i, (basis, members) in enumerate(groups):
            if len(basis) == len(lab) and all(x == y or "I" in (x, y) for x, y in zip(basis, lab)):
                merged = "".join(x if x != "I" else y for x, y in zip(basis, lab))
                groups[i] = (merged, members + [lab])
                break
        else:
            groups.append((lab, [lab]))
    return {b.replace("I", "Z"): m for b, m in groups}


def measurement_circuit(circuit: QuantumCircuit, basis: str) -> QuantumCircuit:
    """Copy of a measurement-free circuit with basis rotations and a full measurement."""
    n = circuit.num_qubits
    basis = _check_label(basis, n)
    if any(inst.operation.name == "measure" for inst in circuit.data):
        raise ValueError("pass a circuit without measurements")
    qc = QuantumCircuit(n, name="meas_" + basis)
    qc.compose(circuit, inplace=True)
    qc.add_register(ClassicalRegister(n, "c"))
    for q in range(n):
        p = basis[n - 1 - q]
        if p == "X":
            qc.h(q)
        elif p == "Y":
            qc.sdg(q)
            qc.h(q)
    qc.barrier()
    qc.measure(range(n), range(n))
    return qc


# ---------------------------------------------------------------- readout
def readout_calibration_circuits(num_qubits: int) -> List[QuantumCircuit]:
    """[all-zeros, all-ones] preparation + measurement circuits."""
    out = []
    for state in (0, 1):
        qc = QuantumCircuit(num_qubits, num_qubits, name="cal_{}".format(state))
        if state:
            qc.x(range(num_qubits))
        qc.barrier()
        qc.measure(range(num_qubits), range(num_qubits))
        out.append(qc)
    return out


def pinned_calibration_circuits(circuit: QuantumCircuit) -> List[QuantumCircuit]:
    """All-0 / all-1 calibration with one CZ per two-qubit edge of circuit.

    CZ is diagonal, so the ideal output stays all-0 / all-1; the CZs only
    give a remote layout pass the payload's interaction graph, so the
    calibration tends to land on the payload's physical qubits.
    """
    n = circuit.num_qubits
    index = {q: i for i, q in enumerate(circuit.qubits)}
    edges, seen = [], set()
    for inst in circuit.data:
        if inst.operation.name in ("barrier", "measure") or len(inst.qubits) < 2:
            continue
        if len(inst.qubits) != 2:
            raise ValueError("cannot pin calibration to a {}-qubit gate".format(len(inst.qubits)))
        a, b = index[inst.qubits[0]], index[inst.qubits[1]]
        if frozenset((a, b)) not in seen:
            seen.add(frozenset((a, b)))
            edges.append((a, b))
    out = []
    for state in (0, 1):
        qc = QuantumCircuit(n, n, name="pincal_{}".format(state))
        if state:
            qc.x(range(n))
        qc.barrier()
        for a, b in edges:
            qc.cz(a, b)
        qc.barrier()
        qc.measure(range(n), range(n))
        out.append(qc)
    return out


@dataclass
class ReadoutCalibration:
    """Independent bit flips: e0[i] = P(read 1 | prepared 0), e1[i] = P(read 0 | prepared 1)."""

    e0: np.ndarray
    e1: np.ndarray

    @classmethod
    def from_counts(cls, counts_zeros: Mapping[str, float], counts_ones: Mapping[str, float]):
        c0, c1 = normalize_counts(counts_zeros), normalize_counts(counts_ones)
        n = len(next(iter(c0)))
        e0 = np.array([marginal_counts(c0, [i]).get("1", 0) / sum(c0.values()) for i in range(n)])
        e1 = np.array([marginal_counts(c1, [i]).get("0", 0) / sum(c1.values()) for i in range(n)])
        return cls(e0, e1)

    def expectation(self, counts: Mapping[str, float], bits: Sequence[int]) -> Tuple[float, float]:
        """Readout-corrected <Z...Z> over bits, with the raw error divided by prod(1 - e0 - e1).

        Under independent flips the parity of bit i is damped by (1 - e0 - e1)
        and shifted by (e1 - e0); inverting each bit's 2x2 confusion matrix on
        the marginal distribution undoes both exactly.
        """
        bits = list(bits)
        marg = marginal_counts(counts, bits)
        k = len(bits)
        p = np.zeros(2 ** k)
        for key, v in marg.items():
            p[int(key, 2) if key else 0] += v
        t = (p / p.sum()).reshape((2,) * k)
        for axis in range(k):
            b = bits[k - 1 - axis]
            a = np.array([[1 - self.e0[b], self.e1[b]], [self.e0[b], 1 - self.e1[b]]])
            if a[0, 0] + a[1, 1] - 1 <= 1e-9:
                raise ValueError("bit {} confusion matrix is singular (e0+e1>=1)".format(b))
            t = np.moveaxis(np.tensordot(np.linalg.inv(a), t, axes=([1], [axis])), 0, axis)
        q = t.reshape(-1)
        signs = np.array([-1.0 if bin(i).count("1") % 2 else 1.0 for i in range(2 ** k)])
        _, se = parity_expectation(counts, bits)
        gain = float(np.prod([1 - self.e0[b] - self.e1[b] for b in bits]))
        return float(signs @ q), float(se / gain)


# ---------------------------------------------------------------- ZNE
def fold_gates(circuit: QuantumCircuit, scale: int, gates: Iterable[str] = TWO_QUBIT_GATES) -> QuantumCircuit:
    """Every listed gate G becomes G (G^dag G)^k with barriers between folds; scale = 2k+1."""
    if scale < 1 or int(scale) != scale or scale % 2 != 1:
        raise ValueError("local folding needs an odd integer scale")
    k = (int(scale) - 1) // 2
    gates = set(gates)
    out = circuit.copy_empty_like()
    for inst in circuit.data:
        out.append(inst)
        if inst.operation.name in gates:
            for _ in range(k):
                out.barrier(inst.qubits)
                out.append(inst.operation.inverse(), inst.qubits)
                out.barrier(inst.qubits)
                out.append(inst.operation, inst.qubits)
    return out


@dataclass
class Extrapolation:
    value: float
    stderr: float


def extrapolate_linear(scales: Sequence[float], values: Sequence[float],
                       stderrs: Sequence[float] | None = None) -> Extrapolation:
    """Least-squares line through (scale, value), evaluated at scale 0 (unclipped)."""
    x = np.asarray(scales, float)
    y = np.asarray(values, float)
    s = np.zeros_like(y) if stderrs is None else np.asarray(stderrs, float)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("need at least two (scale, value) points")
    w = np.linalg.pinv(np.vander(x, 2))[-1]
    return Extrapolation(float(w @ y), float(np.sqrt(np.sum((w * s) ** 2))))


# ---------------------------------------------------------------- export
def to_qasm(circuit: QuantumCircuit) -> str:
    """OpenQASM 2 with qelib1 gates only (barriers kept); checked with Qiskit's strict parser."""
    if not any(i.operation.name == "measure" for i in circuit.data):
        raise ValueError("circuit has no measurements; hardware runs need final measurements")
    text = qasm2.dumps(transpile(circuit, basis_gates=QASM_BASIS, optimization_level=0))
    if "\ngate " in text or text.startswith("gate "):
        raise ValueError("export produced custom gate definitions")
    qasm2.loads(text)
    return text
