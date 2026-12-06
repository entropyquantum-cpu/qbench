# qbench

A small benchmark suite with exact reference values, for scoring error mitigation on
simulators and on IBM quantum hardware. Standalone: it needs only numpy and qiskit (its own
`qbench.mitigation` module does measurement circuits, readout correction, folding,
extrapolation and QASM export).

## Why

To know whether a mitigation method helps on a real device you need circuits whose true
answer is known exactly and that fit a small lab's limits (12 qubits, 8 circuits per job).
qbench provides three such benchmarks, packs each into one hardware-sized job, and scores
the returned counts (raw, readout-corrected, readout + ZNE) against statevector values.
Later lab projects (QAOA, Ising dynamics) use it to decide which mitigation to trust.

## Usage

```bash
pip install "git+https://github.com/entropyquantum-cpu/qbench@v0.2.0"   # numpy + qiskit only
pip install qiskit-aer pytest                                            # to simulate / test
```

```python
from qbench import default_suite, plan_job, evaluate, run_plan_aer

for bench in default_suite(6):               # ghz6, mirror6, tfim6 (2 Trotter steps)
    plan = plan_job(bench, scales=(1, 3), calibration="pinned")   # <= 8 circuits
    qasm = plan.qasm()                       # submit to hardware, or simulate:
    counts = run_plan_aer(plan.circuits, shots=4096)
    print(evaluate(plan, counts)["mae"])     # {'raw': ..., 'rem': ..., 'zne': ...}
```

Benchmarks (`qbench.suite`):
- `ghz(n)`: linear GHZ; X^n and an even-weight Z parity, both exactly +1.
- `mirror(n, layers, seed)`: random single-qubit Cliffords and nearest-neighbour CX,
  then the exact inverse; every Z_i and Z^n exactly +1.
- `tfim(n, steps, J, h, dt)`: first-order Trotter circuit of the open-chain transverse-field
  Ising model from |0...0>; all Z_i, Z_i Z_{i+1}, X_i with exact values for the Trotter
  circuit (cross-checked against a matrix-exponential product in the tests).

`plan_job` calibration options: `plain` (all-0/all-1), `pinned` (CZ-per-edge
circuits sharing the payload's interaction graph, so a remote compiler is more likely to
put them on the same qubits) or `none`. Measurement bases are grouped qubit-wise, so
tfim6 needs only 2 bases x 2 scales + 2 calibration = 6 circuits.

No network access, no credentials; qbench never talks to IBM itself.

## Results

**Noisy simulation only (not hardware).** FakeKingston noise model from qiskit-ibm-runtime,
Aer, circuits scheduled ALAP (idle qubits decohere), 4096 shots, local CX folding at
scales 1 and 3, linear extrapolation (unclipped). Script: `benchmarks/suite_fake_backend.py`,
data: `benchmarks/results_FakeKingston.json`. "remote" = every circuit compiled separately
at optimisation level 3, as a remote compiler does; "fixed" = all circuits on the payload's
qubits. Numbers are mean absolute errors over each benchmark's observables.

| benchmark (2q gates) | compile / calibration | raw | readout-corrected | + ZNE (1,3) |
|---|---|---|---|---|
| ghz6 (5) | remote / plain | 0.090 | 0.044 | 0.020 |
| ghz6 (5) | fixed / plain | 0.091 | 0.017 | 0.010 |
| ghz6 (5) | remote / pinned | 0.090 | 0.008 | 0.033 |
| mirror6 (10) | remote / plain | 0.040 | 0.026 | 0.019 |
| mirror6 (10) | fixed / plain | 0.050 | 0.024 | 0.006 |
| mirror6 (10) | remote / pinned | 0.040 | 0.013 | 0.017 |
| tfim6 (20) | remote / plain | 0.018 | 0.014 | 0.019 |
| tfim6 (20) | fixed / plain | 0.021 | 0.014 | 0.021 |
| tfim6 (20) | remote / pinned | 0.018 | 0.013 | 0.020 |

What this shows, in simulation:
- Under remote-style compilation the plain calibration circuits were placed on qubits
  [10, 21, 23, 60, 148, 151] while the GHZ payload went to [147..152]; readout correction
  was then 2.5x less accurate for ghz6 (0.044 vs 0.017 with a fixed layout).
- Pinned calibration landed on the payload's qubits for ghz6 and mirror6, but not for
  tfim6 (payload on [87..98], calibration on [147..152]): pinning raises the chance of a
  match, it does not guarantee it.
- Pinned calibration also absorbs CZ errors and over-corrects: ghz6 readout-corrected
  values were 1.006 (Z^6) and 1.010 (X^6) against an exact 1, and adding ZNE on top
  overshot further (1.02, 1.04). Pinned calibration plus ZNE is not a safe default.
- For tfim6 the observables are small (|value| <= 0.63) and their errors are near shot
  noise; 2-point ZNE (variance x2.5) did not help there.

Hardware: none yet for qbench itself. Earlier lab GHZ6 runs on ibm_kingston (lab experiments
19 and 20) went from raw MAE 0.171 to 0.085 with plain calibration + 2-point ZNE, the same
method qbench implements. The first qbench hardware job will compare plain and pinned calibration.

Unit tests: 17 passed (`python -m pytest -q`, exact and noisy Aer simulation, no credentials).

## Changelog

- 0.2.0: standalone. 0.1.x pinned a git dependency that is no longer publicly installable, so a
  fresh `pip install` of qbench 0.1.x fails. The few pieces qbench needs now live in
  `qbench.mitigation` (same behaviour; 8 new tests, including exact recovery of parities
  under independent readout flips). Dependencies: numpy and qiskit.
- 0.1.1 (never tagged): QASM export fix: the 0.1.0 exporter emitted the undefined
  generic `u` gate. With 0.1.0, `JobPlan.qasm()` for the mirror and TFIM benchmarks
  contained `u(...)` lines that strict QASM 2 parsers reject (GHZ was unaffected). New
  test parses every plan's QASM with Qiskit's strict parser.
- 0.1.0: GHZ, mirror and Trotterised-TFIM benchmarks, job planning, scoring.

## License

Apache-2.0
