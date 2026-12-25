# Agentic 4D Hemodynamic AI: Morphology-Aware, Physics-Verified Cardiovascular Flow Modeling

[![Project Status: Active Development](https://img.shields.io/badge/Project%20Status-Active%20Development-blue.svg)](https://github.com)
[![Python 3.11](https://img.shields.io/badge/python-3.11-brightgreen.svg)](https://www.python.org/downloads/)
[![PyTorch 2.6.0+cu124](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C.svg)](https://pytorch.org/)
[![CUDA Enabled](https://img.shields.io/badge/CUDA-12.4%20(RTX%204050)-green.svg)](https://developer.nvidia.com/cuda-toolkit)

> [!IMPORTANT]
> **Project Status: Active Research & Ongoing Development (16-Week Identifiability & Reliability Plan)**  
> **Central Study:** *Can We Trust Reconstructed Arterial Pressure and Shear? Reliability and Identifiability of Physics-Informed Reconstruction in Pulsatile Stenotic Flow*  
> This engineering study uses idealized 2D axisymmetric stenotic arteries (`D = 6 mm`, diameter reductions `20% / 30% / 40%`, `Re = 100 / 300`, Womersley `alpha = 5`) to quantify when sparse velocity observations uniquely identify trans-stenotic pressure drop $\Delta p(t)$ and wall shear stress $\tau_w(t)$, compare a cylindrical PINN fairly against a physics-based conventional inverse solver, and test frozen failure-warning rules across unseen stenosis severity. *(Previously completed 3D coronary CFD & architecture benchmarking notebooks 01–04 remain archived as exploratory groundwork.)*

A scientific machine learning research framework investigating five core research questions:
1. **RQ1 — Identifiability:** What can sparse velocity measurements uniquely identify when viscosity $\mu$ and inlet waveform harmonics are partly unknown?
2. **RQ2 — Output Sensitivity:** Do pressure drop $\Delta p(t)$ and throat wall shear $\tau_w(t)$ fail together when sensor radial placement (`Layout A` vs. `Layout B`) or `3%` Gaussian noise changes?
3. **RQ3 — Failure Modes:** Which failures (incomplete optimization vs. sparse/noisy data vs. `1.2x` viscosity mismatch) escape local PDE and integral mass/momentum conservation checks?
4. **RQ4 — Blind Failure Flagging:** Can separate calibrated warning rules (`C1/C2` cut-offs frozen before seeing test labels) reliably withhold bad $\Delta p$ or $\tau_w$ estimates on unseen stenosis severity (`T1/T2`)?
5. **RQ5 — Targeted Measurement:** Which single extra trace (`r/R = 0.40`, `r/R = 0.90`, or max-separation sensor) or independent viscosity constraint best resolves ambiguity?

---

## Project Structure

```text
agentic-4d-hemodynamic-ai/
├── data/
│   ├── raw/                  # Raw VMR/SimVascular CFD benchmarks (aorta, coronary, pulmonary)
│   ├── processed/            # Normalized space-time datasets
│   └── metadata/
│       ├── case_manifest.csv         # Master registry of audited patient geometries & units
│       └── boundary_conditions.csv   # Documented inlet/outlet boundary parameters
├── notebooks/
│   ├── 01_geometry_and_physics_walkthrough.ipynb    # Initial geometry & Navier-Stokes walkthrough
│   ├── EDA.ipynb                                    # Geometry, morphology & Phase 2 CFD intake (0140_H_CORO_KD)
│   ├── 03_baseline_4d_pinn.ipynb                    # Phase 4 Baseline 4D PINN development
│   └── 04_architecture_benchmarking.ipynb           # Phase 5 Controlled 3-architecture PINN benchmark
├── src/
│   ├── geometry/             # Mesh processing & vascular morphology utilities (archived groundwork)
│   ├── physics/              # Navier-Stokes residuals, non-dimensional scales, Womersley/time helpers
│   ├── pinn/                 # Axisymmetric cylindrical PINN & inverse reconstruction solvers
│   ├── evaluation/           # Integral mass/momentum checks, failure flags & risk-coverage audit
│   ├── selection/            # Active extra sensor / discriminating observation selector (RQ5)
│   └── agents/               # Reserved (deferred from core 16-week reliability study)
├── tests/                    # Unit & regression test suites (physics + geometry)
├── experiments/              # Controlled benchmark runs & ablation studies
├── results/                  # Checkpoints, validation plots & diagnostic reports
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Environment Setup

### 1. Python Environment
This project requires **Python 3.11** for stable compatibility with scientific C/C++ extensions, PyVista, VTK, and PyTorch CUDA builds.

```bash
# Create virtual environment
py -3.11 -m venv .venv

# Activate virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch with CUDA Support
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 3. Install Scientific and Agent Dependencies
```bash
pip install -r requirements.txt
```

---

## Roadmap & Milestones

- [x] **Exploratory Groundwork (Phases 0–5 Archived):** CUDA physics engine (`src/physics/`), branch-aware morphology (`src/geometry/`), `19/19` unit tests, and 3D `0140_H_CORO_KD` PINN benchmarking (`notebooks/01–04`).
- [ ] **Weeks 1–2 (Active — RQ1):** Analytical Womersley straight-tube identifiability control (`Womersley_Identifiability.py`, `alpha in {2, 5, 10}`, viscosity ratios `{0.8, 1.0, 1.2}`).
- [ ] **Weeks 3–5 (CFD Reference Suite):** Verify 6 transient axisymmetric laminar stenotic cases (`D1/D2: 20%`, `C1/C2: 30%`, `T1/T2: 40%` at `Re = 100, 300`, `<1%` cycle change, `<2%` mesh/step refinement).
- [ ] **Weeks 6–7 (Inverse Baselines):** Split scoring vs. fitting sensor files; implement conventional `(a, b)` inverse optimizer and cylindrical PINN `(r, z, sin(wt), cos(wt)) -> (u_r, u_z, p)` (`4 x 64 tanh`).
- [ ] **Weeks 8–12 (RQ2 & RQ3):** Evaluate `Layout A (0.65)` vs. `Layout B (0.90)` at clean & `3%` noise; audit 4 failure modes (`Control`, `10% budget`, `Observation`, `1.2x mu`) with withheld mass & axial momentum balances.
- [ ] **Weeks 13–14 (RQ4):** Calibrate 5 warning rules on `C1/C2` (`~75%` target coverage), freeze thresholds, and blind-test `risk`, `coverage`, and `missed-failure rate` on unseen `T1/T2`.
- [ ] **Weeks 15–16 (RQ5 & Report):** Evaluate single extra velocity trace / independent viscosity resolution, compile risk–coverage curves, paired error tables, and final report.
