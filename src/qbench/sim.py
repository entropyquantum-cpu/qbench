"""Run job plans on Aer: ideal, a simple noise model, or a fake backend with idle noise."""
from __future__ import annotations

from typing import Dict, List, Sequence

from qiskit import QuantumCircuit, transpile


def run_plan_aer(circuits: Sequence[QuantumCircuit], shots: int = 4096, backend=None, noise_model=None,
                 layout: Sequence[int] | None = None, schedule: bool = True, seed: int = 1) -> List[Dict[str, int]]:
    """Sample counts for circuits.

    With backend (e.g. a qiskit-ibm-runtime fake backend), circuits are
    transpiled at optimisation level 0 onto layout (one fixed layout for every
    circuit) and scheduled ALAP so that idle qubits decohere during delays.
    Without backend, the circuits run on AerSimulator with noise_model (or ideal).
    """
    from qiskit_aer import AerSimulator

    if backend is not None:
        sim = AerSimulator.from_backend(backend, seed_simulator=seed)
        tc = transpile(list(circuits), backend, initial_layout=list(layout) if layout is not None else None,
                       optimization_level=0, scheduling_method="alap" if schedule else None,
                       seed_transpiler=seed)
    else:
        sim = AerSimulator(noise_model=noise_model, seed_simulator=seed)
        tc = transpile(list(circuits), basis_gates=["rz", "sx", "x", "cx", "id", "u", "h", "cz"],
                       optimization_level=0)
    res = sim.run(tc, shots=shots).result()
    return [res.get_counts(i) for i in range(len(tc))]
