"""qbench default suite on a noisy simulator (NOT hardware).

FakeKingston noise model (qiskit-ibm-runtime), ALAP scheduling (idle decoherence).
Two compilation modes:
  fixed  - every circuit of a plan on the same 6 physical qubits (opt level 0)
  remote - every circuit transpiled separately at optimisation level 3, like a
           remote compiler would (calibration circuits may land elsewhere)
Calibration: plain vs pinned (CZ per edge). ZNE: local CX folding, scales 1 and 3.
"""
import json
import sys

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

from qbench import default_suite, evaluate, plan_job


def run_remote_like(circuits, backend, shots, seed):
    sim = AerSimulator.from_backend(backend, seed_simulator=seed)
    tc = [transpile(c, backend, optimization_level=3, scheduling_method="alap", seed_transpiler=seed)
          for c in circuits]
    res = sim.run(tc, shots=shots).result()
    layouts = [sorted(t.layout.final_index_layout()[:c.num_qubits]) for t, c in zip(tc, circuits)]
    return [res.get_counts(i) for i in range(len(tc))], layouts


def run_fixed(circuits, backend, layout, shots, seed):
    sim = AerSimulator.from_backend(backend, seed_simulator=seed)
    tc = transpile(list(circuits), backend, initial_layout=layout, optimization_level=0,
                   scheduling_method="alap", seed_transpiler=seed)
    res = sim.run(tc, shots=shots).result()
    return [res.get_counts(i) for i in range(len(tc))]


def main(backend_name="FakeKingston", shots=4096, seed=5):
    from qiskit_ibm_runtime import fake_provider
    be = getattr(fake_provider, backend_name)()
    out = []
    for b in default_suite(6):
        for cal in ("plain", "pinned"):
            p = plan_job(b, scales=(1, 3), calibration=cal)
            counts, layouts = run_remote_like(p.circuits, be, shots, seed)
            r = evaluate(p, counts)
            r.update(mode="remote", calibration=cal, layouts=layouts)
            out.append(r)
            print(b.name, cal, "remote", {k: round(v, 4) for k, v in r["mae"].items()}, flush=True)
            if cal == "plain":
                fixed_layout = layouts[-1]  # payload layout chosen by the remote-like compile
                # keep virtual->physical order of the payload circuit
                t = transpile(p.circuits[-1], be, optimization_level=3, seed_transpiler=seed)
                order = t.layout.final_index_layout()[:b.num_qubits]
                r2 = evaluate(p, run_fixed(p.circuits, be, order, shots, seed))
                r2.update(mode="fixed", calibration=cal, layouts=[order])
                out.append(r2)
                print(b.name, cal, "fixed ", {k: round(v, 4) for k, v in r2["mae"].items()}, flush=True)
    json.dump(out, open("benchmarks/results_{}.json".format(backend_name), "w"), indent=1, default=float)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
