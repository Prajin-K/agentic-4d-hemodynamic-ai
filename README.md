# Agentic 4D Hemodynamic AI: Morphology-Aware, Physics-Verified Cardiovascular Flow Modeling

[![Project Status: Active Development](https://img.shields.io/badge/Project%20Status-Active%20Development-blue.svg)](https://github.com)
[![Python 3.11](https://img.shields.io/badge/python-3.11-brightgreen.svg)](https://www.python.org/downloads/)
[![PyTorch 2.6.0+cu124](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C.svg)](https://pytorch.org/)
[![CUDA Enabled](https://img.shields.io/badge/CUDA-12.4%20(RTX%204050)-green.svg)](https://developer.nvidia.com/cuda-toolkit)

> [!IMPORTANT]
> **Project Status: Active Research & Ongoing Development (Restructured Path 1 Scope)**  
> This repository implements a **Geometry-Adaptive, Physics-Verified 4D Hemodynamic Framework** focused on **stenotic arteries**, **three matched-budget PINN architectures** (`Standard_MLP`, `Periodic_Fourier`, `Residual_Gated`), **independent integral & energy conservation verification (RQ3)**, and **fixed-budget automated self-correction (RQ4)**.  
> **Modality Bridge (Path 1):** Validated quantitatively against high-resolution CFD ground truth (including MRI-resolution noisy voxel intake without manual FEM coordinate pre-extraction), plus an out-of-distribution clinical 4D Flow MRI demonstration. Unrelated disease-classification and compliant-wall PWV claims are explicitly deferred.

A modular scientific computing and AI research framework investigating four core research questions:
1. **RQ1:** How do stenosis severity, vessel curvature, and pulsatile dimensionless parameters (`Re`, `Wo`, `St`) affect PINN accuracy and compute cost?
2. **RQ2:** Can geometric and dimensionless physical descriptors predict the best neural architecture among the three candidate PINNs?
3. **RQ3:** Can independent **integral mass, momentum, and energy conservation checks** reliably detect erroneous hemodynamic predictions (where pointwise PDE residuals fail)?
4. **RQ4:** Can an automated **closed-loop self-correction mechanism** improve accuracy on unseen vascular geometries under a **fixed compute budget**?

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
│   ├── geometry/             # Boundary extraction, normalization, centerlines & morphology metrics
│   ├── physics/              # 4D Navier-Stokes residuals, non-dimensionalization, Carreau-Yasuda rheology
│   ├── pinn/                 # Baseline 4D PINN & architecture variants (upcoming Phase 4-5)
│   ├── evaluation/           # Independent physics verifier & error metrics (upcoming Phase 6)
│   ├── selection/            # Morphology-aware architecture selector (upcoming Phase 7)
│   └── agents/               # LangGraph orchestrator, deterministic tools & RAG (upcoming Phase 8)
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

- [x] **Phase 0:** Repository, D-drive storage setup, CUDA environment verification, and fluid physics engine (`src/physics/`).
- [x] **Phase 1:** 3D vascular mesh representation, boundary tagging, and normalization (`src/geometry/mesh_tools.py`).
- [x] **Phase 2:** CFD reference data audit, velocity/pressure inspection, unit standardization, and leakage-free splits (`0140_H_CORO_KD`).
- [x] **Phase 3:** Branch-aware morphology extraction (centerlines, curvature, tortuosity, bifurcation angles, 8D feature vector).
- [x] **Phase 4:** Baseline 4D PINN `(x, y, z, t) -> (u, v, w, p)` on controlled Poiseuille (`0.86%` vel / `4.60%` press) & real coronary `0140_H_CORO_KD`.
- [x] **Phase 5:** Controlled architecture benchmarking on `0140_H_CORO_KD` (`Periodic_Fourier` best velocity `66.54%` Rel $L_2$; `Residual_Gated` best pressure `4.00%` Rel $L_2$ & momentum residual `0.0498`; `Standard_MLP` best continuity `0.0411`), empirically proving that low pointwise PDE residuals do not guarantee flow accuracy.
- [ ] **Phase 6 (Active — RQ3):** Independent integral mass, boundary energy-flux (`energy_flux.py`), and deliberate error-injection verification pipeline (`notebooks/05_physics_verification.ipynb` -> `src/evaluation/`).
- [ ] **Phase 7 (RQ1 & RQ2 + Path 1 MRI Intake):** MRI-voxel intake adapter (coarse noisy velocity voxels + lumen mask, zero pressure labels) paired with controlled stenotic-artery CFD ground-truth sweeps (stenosis severity, curvature, `Re`/`Wo`) and morphology-aware architecture selection (`src/selection/`).
- [ ] **Phase 8 (RQ4):** Closed-loop fixed-budget self-correcting solver (`src/agents/` deterministic LangGraph orchestration triggered by Phase 6 conservation diagnostics).
- [ ] **Phase 9 (Validation & Real MRI Demo):** Multi-seed cross-geometry error, compute-budget regret, verification ROC/FPR, and out-of-distribution public 4D Flow MRI demonstration.
- [ ] **Phase 10:** Final integration, systematic literature review, and manuscript preparation.
