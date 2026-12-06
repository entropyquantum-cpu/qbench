"""Turn benchmarks into hardware-sized jobs and score the returned counts.

A plan for one benchmark is: two readout-calibration circuits, then one
measurement circuit per qubit-wise-commuting basis group, at every fold
scale. It must fit the lab's per-job circuit limit (default 8).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit

from .mitigation import (ReadoutCalibration, extrapolate_linear, fold_gates, group_qubitwise_commuting,
                         measurement_circuit, pauli_expectation, pinned_calibration_circuits,
                         readout_calibration_circuits, to_qasm)
from .suite import Benchmark


@dataclass
class JobPlan:
    benchmark: Benchmark
    scales: List[int]
    calibration: str
    labels: List[str] = field(default_factory=list)
    circuits: List[QuantumCircuit] = field(default_factory=list)
    groups: Dict[str, List[str]] = field(default_factory=dict)

    def qasm(self) -> List[str]:
        return [to_qasm(c) for c in self.circuits]

    def __len__(self):
        return len(self.circuits)


def plan_job(bench: Benchmark, scales: Sequence[int] = (1, 3), calibration: str = "plain",
             max_circuits: int = 8) -> JobPlan:
    """Build the circuit list for one benchmark.

    calibration: 'plain' (all-0/all-1, no two-qubit gates), 'pinned'
    (mitigation.pinned_calibration_circuits: one CZ per edge, same interaction
    graph as the payload) or 'none'.
    """
    scales = [int(s) for s in scales]
    groups = group_qubitwise_commuting(bench.observables)
    plan = JobPlan(bench, scales, calibration, groups=groups)
    n = bench.num_qubits
    if calibration == "plain":
        cal = readout_calibration_circuits(n)
    elif calibration == "pinned":
        cal = pinned_calibration_circuits(bench.circuit)
    elif calibration == "none":
        cal = []
    else:
        raise ValueError("calibration must be 'plain', 'pinned' or 'none'")
    for c, lab in zip(cal, ("cal0", "cal1")):
        plan.circuits.append(c)
        plan.labels.append(lab)
    for basis in groups:
        mc = measurement_circuit(bench.circuit, basis)
        for s in scales:
            plan.circuits.append(fold_gates(mc, s) if s != 1 else mc)
            plan.labels.append("{}|s{}".format(basis, s))
    if len(plan.circuits) > max_circuits:
        raise ValueError("plan needs {} circuits > limit {}; use fewer scales".format(
            len(plan.circuits), max_circuits))
    return plan


def evaluate(plan: JobPlan, counts: Sequence[Mapping[str, float]]) -> Dict:
    """Score counts (in plan order) against the exact values.

    Returns per-observable raw / readout-corrected (rem) / rem+linear ZNE
    estimates with standard errors, and the mean absolute error of each
    method. ZNE values are unclipped. Without calibration circuits 'rem'
    equals 'raw'.
    """
    if len(counts) != len(plan.circuits):
        raise ValueError("expected {} count dicts, got {}".format(len(plan.circuits), len(counts)))
    by_label = dict(zip(plan.labels, counts))
    cal = None
    if "cal0" in by_label:
        cal = ReadoutCalibration.from_counts(by_label["cal0"], by_label["cal1"])
    n = plan.benchmark.num_qubits
    rows = {}
    for basis, members in plan.groups.items():
        for lab in members:
            raw_s, rem_s = [], []
            for s in plan.scales:
                c = by_label["{}|s{}".format(basis, s)]
                raw_s.append(pauli_expectation(c, lab))
                if cal is not None:
                    bits = [q for q in range(n) if lab[n - 1 - q] != "I"]
                    rem_s.append(cal.expectation(c, bits))
                else:
                    rem_s.append(raw_s[-1])
            row = {"exact": plan.benchmark.exact[lab], "raw": raw_s[0], "rem": rem_s[0],
                   "raw_by_scale": raw_s, "rem_by_scale": rem_s}
            if len(plan.scales) >= 2:
                z = extrapolate_linear(plan.scales, [v for v, _ in rem_s], [e for _, e in rem_s])
                row["zne"] = (z.value, z.stderr)
            rows[lab] = row
    methods = ["raw", "rem"] + (["zne"] if len(plan.scales) >= 2 else [])
    mae = {m: float(np.mean([abs(r[m][0] - r["exact"]) for r in rows.values()])) for m in methods}
    return {"benchmark": plan.benchmark.name, "observables": rows, "mae": mae}
