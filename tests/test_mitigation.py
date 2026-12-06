"""Tests for qbench.mitigation (standalone since 0.2.0)."""
import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm2

from qbench.mitigation import (ReadoutCalibration, extrapolate_linear, fold_gates, group_qubitwise_commuting,
                               marginal_counts, measurement_circuit, parity_expectation, pauli_expectation,
                               pinned_calibration_circuits, readout_calibration_circuits, to_qasm)


def _flip(dist, e0, e1):
    """Apply independent readout flips (exactly, on probabilities) to a {bitstring: p} dict."""
    n = len(next(iter(dist)))
    out = {}
    for key, p in dist.items():
        for j in range(2 ** n):
            obs = format(j, "0{}b".format(n))
            w = p
            for b in range(n):
                t, o = key[n - 1 - b], obs[n - 1 - b]
                pf = e0[b] if t == "0" else e1[b]
                w *= pf if t != o else 1 - pf
            out[obs] = out.get(obs, 0) + w
    return out


def test_readout_correction_is_exact_for_independent_flips():
    e0, e1 = [0.02, 0.05, 0.01], [0.04, 0.08, 0.03]
    cal = ReadoutCalibration.from_counts(_flip({"000": 1.0}, e0, e1), _flip({"111": 1.0}, e0, e1))
    assert np.allclose(cal.e0, e0) and np.allclose(cal.e1, e1)
    ghz = _flip({"000": 0.5, "111": 0.5}, e0, e1)
    for bits, exact in (([0, 1], 1.0), ([0, 1, 2], 0.0), ([2], 0.0), ([1, 2], 1.0)):
        val, se = cal.expectation(ghz, bits)
        assert val == pytest.approx(exact, abs=1e-12)
    raw, _ = parity_expectation(ghz, [0, 1])
    assert raw < 0.9


def test_singular_calibration_raises():
    cal = ReadoutCalibration(np.array([0.5]), np.array([0.5]))
    with pytest.raises(ValueError):
        cal.expectation({"0": 5, "1": 5}, [0])


def test_marginal_and_parity_conventions():
    counts = {"10": 30, "01": 70}          # bit 0 is the rightmost character
    assert marginal_counts(counts, [0]) == {"0": 30, "1": 70}
    assert parity_expectation(counts, [0])[0] == pytest.approx(-0.4)
    assert pauli_expectation(counts, "ZZ")[0] == pytest.approx(-1.0)
    assert pauli_expectation(counts, "II") == (1.0, 0.0)
    assert parity_expectation({"0 1": 10}, [0])[0] == -1.0   # register spaces are removed
    from qbench.mitigation import normalize_counts
    assert normalize_counts({"1": 3, "01": 2}, 3) == {"001": 5}
    with pytest.raises(ValueError):
        normalize_counts({"0101": 1}, 3)


def test_grouping_and_measurement_basis():
    g = group_qubitwise_commuting(["ZI", "IZ", "XX", "ZZ"])
    assert g == {"ZZ": ["ZI", "IZ", "ZZ"], "XX": ["XX"]}
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    m = measurement_circuit(qc, "XY")
    names = [i.operation.name for i in m.data]
    assert names.count("measure") == 2 and "sdg" in names


def test_fold_gates_keeps_unitary_and_scales_two_qubit_count():
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cz(1, 2)
    f = fold_gates(qc, 5)
    assert sum(i.operation.name in ("cx", "cz") for i in f.data) == 10
    assert Operator(f.remove_operations("barrier") if hasattr(f, "remove_operations") else f).equiv(Operator(qc))
    with pytest.raises(ValueError):
        fold_gates(qc, 2)


def test_linear_extrapolation():
    z = extrapolate_linear([1, 3], [0.8, 0.4], [0.01, 0.01])
    assert z.value == pytest.approx(1.0)
    assert z.stderr == pytest.approx(0.01 * np.hypot(1.5, 0.5))


def test_calibration_circuits_and_qasm():
    plain = readout_calibration_circuits(3)
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    pinned = pinned_calibration_circuits(qc)
    assert sum(i.operation.name == "cz" for i in pinned[1].data) == 2
    for c in plain + pinned:
        qasm2.loads(to_qasm(c))
    with pytest.raises(ValueError):
        to_qasm(qc)


def test_no_dependency_on_other_lab_packages():
    import qbench, sys
    assert "noisekit" not in sys.modules
