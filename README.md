# Agentic 4D Hemodynamic Identifier & Multi-Class Disease Classifier AI

An agent-assisted, morphology-aware computational framework for modeling continuous 4D vascular hemodynamics across **Aortic**, **Coronary**, and **Pulmonary** vascular geometries using Physics-Informed Neural Networks (PINNs) and Spatiotemporal Physics Transformers, coupled with independent physics verification and automated cardiovascular risk stratification.

---

## Project Structure

```
vascular-agentic-pinn/
├── data/
│   ├── raw/
│   │   ├── aorta/            # Raw VMR/SimVascular aorta cases (.vtp, .vtu)
│   │   ├── coronary/         # Raw coronary cases
│   │   └── pulmonary/        # Raw pulmonary tree cases
│   ├── processed/            # Normalized space-time point clouds (.npz, .h5)
│   └── metadata/
│       ├── case_manifest.csv # Master registry of audited patient geometries
│       └── boundary_conditions.csv # Documented inlet/outlet parameters
├── notebooks/
│   ├── 01_dataset_audit.ipynb      # Phase 1 mesh and CFD verification
│   ├── 02_mesh_visualization.ipynb # 3D mesh rendering & boundary inspection
│   └── 03_morphology_analysis.ipynb # Curvature & tortuosity extraction
├── src/
│   ├── geometry/             # Mesh inspection, boundaries & morphology extraction
│   ├── physics/              # Unsteady Navier-Stokes, non-dimensionalization, Carreau-Yasuda
│   ├── pinn/                 # PyTorch architectures (MLP, Fourier-PINN, ResNet, Transolver)
│   ├── selection/            # Morphology-conditioned architecture selector
│   ├── agents/               # LangGraph orchestrator, RAG agent & MCP tools
│   └── evaluation/           # Independent physics verifier & 15-biomarker extractor
├── experiments/              # Controlled benchmark runs & ablation tests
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

- [x] **Phase 0:** Research scoping, physics formulation, and architecture design.
- [ ] **Phase 1 (Active):** Dataset feasibility audit and case harmonization (1 case per vascular family from VMR).
- [ ] **Phase 2:** Baseline 4D Coordinate PINN implementation on verified aorta case.
- [ ] **Phase 3:** Architecture benchmarking (Fourier-Feature PINN, ResNet-PINN, Transolver).
- [ ] **Phase 4:** Morphology-conditioned architecture selector.
- [ ] **Phase 5:** Independent physics verifier with negative control failure testing.
- [ ] **Phase 6:** 15-biomarker feature extractor & multi-class disease classifier.
- [ ] **Phase 7:** LangGraph agentic workflow integration with closed-loop retries.
- [ ] **Phase 8:** Cross-anatomy generalization and manuscript release.
