import numpy as np
import pytest
from qiskit import QuantumCircuit
from scipy.linalg import expm

from qbench import Benchmark, default_suite, evaluate, ghz, mirror, plan_job, run_plan_aer, tfim


def _pauli_mat(label):
    m = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1.0, -1.0]),
         "Y": np.array([[0, -1j], [1j, 0]])}
    out = np.array([[1.0]])
    for ch in label:  # leftmost = highest qubit, matches kron order for Qiskit's little-endian vector
        out = np.kron(out, m[ch])
    return out


def test_exact_values_ghz_mirror():
    for b in (ghz(5), ghz(6), mirror(5, layers=3, seed=4)):
        assert all(v == pytest.approx(1.0) for v in b.exact.values())


def test_tfim_matches_independent_trotter_product():
    n, steps, J, h, dt = 4, 3, 0.9, 1.1, 0.2
    b = tfim(n, steps=steps, J=J, h=h, dt=dt)
    zz = sum(_pauli_mat("".join("Z" if k in (q, q + 1) else "I" for k in reversed(range(n)))) for q in range(n - 1))
    xx = sum(_pauli_mat("".join("X" if k == q else "I" for k in reversed(range(n)))) for q in range(n))
    step = expm(1j * h * dt * xx) @ expm(1j * J * dt * zz)
    psi = np.zeros(2 ** n, complex); psi[0] = 1
    for _ in range(steps):
        psi = step @ psi
    for lab, val in b.exact.items():
        ref = float(np.real(psi.conj() @ _pauli_mat(lab) @ psi))
        assert val == pytest.approx(ref, abs=1e-9), lab


def test_benchmark_validation():
    qc = QuantumCircuit(2, 2); qc.measure([0, 1], [0, 1])
    with pytest.raises(ValueError):
        Benchmark("bad", qc, ["ZZ"])
    with pytest.raises(ValueError):
        Benchmark("bad", QuantumCircuit(2), ["ZZZ"])


def test_plans_fit_job_limit_and_export():
    for b in default_suite(6):
        for cal in ("plain", "pinned", "none"):
            p = plan_job(b, calibration=cal)
            assert len(p) <= 8
            q = p.qasm()
            assert all(s.startswith("OPENQASM 2.0") for s in q)
    with pytest.raises(ValueError):
        plan_job(tfim(6), scales=(1, 3, 5, 7))


def test_ideal_simulation_scores_near_zero():
    for b in default_suite(4):
        p = plan_job(b, scales=(1, 3))
        res = evaluate(p, run_plan_aer(p.circuits, shots=20000, seed=3))
        for row in res["observables"].values():
            v, e = row["rem"]
            assert abs(v - row["exact"]) < 5 * e + 0.01
        assert res["mae"]["raw"] < 0.03


def test_readout_noise_is_removed():
    from qiskit_aer.noise import NoiseModel, ReadoutError
    nm = NoiseModel()
    nm.add_all_qubit_readout_error(ReadoutError([[0.97, 0.03], [0.06, 0.94]]))
    b = tfim(4, steps=1)
    p = plan_job(b, scales=(1,))
    res = evaluate(p, run_plan_aer(p.circuits, shots=40000, noise_model=nm, seed=5))
    assert res["mae"]["raw"] > 0.03
    assert res["mae"]["rem"] < 0.015


def test_depolarising_noise_zne_helps():
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.03, 2), ["cx"])
    p = plan_job(ghz(4), scales=(1, 3), calibration="none")
    res = evaluate(p, run_plan_aer(p.circuits, shots=40000, noise_model=nm, seed=7))
    assert res["mae"]["zne"] < 0.5 * res["mae"]["raw"]


def test_evaluate_checks_length():
    p = plan_job(ghz(3))
    with pytest.raises(ValueError):
        evaluate(p, [{"000": 1}])


def test_plan_qasm_parses_strictly():
    # tfim and mirror contain arbitrary rotations; the exporter must emit qelib1-only QASM
    from qiskit import qasm2
    for b in default_suite(4):
        for text in plan_job(b, scales=(1, 3)).qasm():
            qasm2.loads(text)
