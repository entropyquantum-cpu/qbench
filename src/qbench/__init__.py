"""qbench: a small benchmark suite with exact reference values, standalone (numpy + qiskit).

suite - benchmark circuits (GHZ, mirror, Trotterised TFIM) with exact Pauli expectation values
plan  - pack a benchmark into one hardware-sized job; score counts (raw / readout / ZNE) vs exact
mitigation - readout correction, Pauli measurement, gate folding, linear extrapolation, QASM export
sim   - run plans on Aer (ideal, noise model, or fake backend with ALAP idle noise)
"""
from .suite import Benchmark, default_suite, exact_expectations, ghz, mirror, tfim
from .plan import JobPlan, evaluate, plan_job
from .sim import run_plan_aer

__version__ = "0.2.0"

__all__ = ["Benchmark", "default_suite", "exact_expectations", "ghz", "mirror", "tfim",
           "JobPlan", "evaluate", "plan_job", "run_plan_aer"]
