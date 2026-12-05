"""qbench: a small benchmark suite with exact reference values, built on noisekit.

suite - benchmark circuits (GHZ, mirror, Trotterised TFIM) with exact Pauli expectation values
plan  - pack a benchmark into one hardware-sized job; score counts (raw / readout / ZNE) vs exact
sim   - run plans on Aer (ideal, noise model, or fake backend with ALAP idle noise)
"""
from .suite import Benchmark, default_suite, exact_expectations, ghz, mirror, tfim
from .plan import JobPlan, evaluate, plan_job
from .sim import run_plan_aer

__version__ = "0.1.0"

__all__ = ["Benchmark", "default_suite", "exact_expectations", "ghz", "mirror", "tfim",
           "JobPlan", "evaluate", "plan_job", "run_plan_aer"]
