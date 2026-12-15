# Agentic 4D Hemodynamic AI: Morphology-Aware, Physics-Verified Cardiovascular Flow Modeling

[![Project Status: Active Development](https://img.shields.io/badge/Project%20Status-Active%20Development-blue.svg)](https://github.com)
[![Python 3.11](https://img.shields.io/badge/python-3.11-brightgreen.svg)](https://www.python.org/downloads/)
[![PyTorch 2.6.0+cu124](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C.svg)](https://pytorch.org/)
[![CUDA Enabled](https://img.shields.io/badge/CUDA-12.4%20(RTX%204050)-green.svg)](https://developer.nvidia.com/cuda-toolkit)

> [!IMPORTANT]
> **Project Status: Active Research & Ongoing Development**  
> This repository is an active, ongoing research implementation of a morphology-aware, physics-verified 4D hemodynamic modeling framework across **Aortic**, **Coronary**, and **Pulmonary** vascular geometries. Core modules are developed and validated incrementally through interactive Jupyter notebooks and `pytest` regression suites.

A modular scientific computing and AI research framework investigating whether **morphology-aware architecture/configuration selection**, combined with **independent physics-based verification** and **agentic orchestration**, improves the accuracy, reliability, computational efficiency, and cross-anatomy generalization of Physics-Informed Neural Networks (PINNs) for unsteady 4D blood flow modeling: `(x, y, z, t) -> (u, v, w, p)`.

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
- [x] **Phase 5:** Controlled architecture benchmarking on `0140_H_CORO_KD` (`Periodic_Fourier` best velocity `66.54%` Rel $L_2$; `Residual_Gated` best pressure `4.00%` Rel $L_2$ & momentum residual `0.0498`; `Standard_MLP` best continuity `0.0411`), empirically establishing the accuracy–physics trade-off.
- [ ] **Phase 5B (Next — Clinical Modality Bridge):** Direct **4D Flow MRI** intake front-end (replacing manual 3D FEM coordinate pre-extraction with voxel-space clinical MRI coordinates while preserving the entire PINN + morphology + physics-verification + LangGraph pipeline).
- [ ] **Phase 6:** Independent physics verification pipeline & error-injection tests.
- [ ] **Phase 7:** Morphology-aware architecture/configuration selector vs. fixed baselines.
- [ ] **Phase 8:** LangGraph agentic orchestration, deterministic scientific tools, RAG & bounded retries.
- [ ] **Phase 9:** Cross-anatomy evaluation (relative L2, MAE/RMSE, selection regret, memory & runtime).
- [ ] **Phase 10:** Final integration, systematic literature review, and research manuscript preparation.
