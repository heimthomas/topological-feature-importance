# Topological Feature Importance (TFI)

Code repository for **Topological Feature Importance: Measuring Latent Manifold Deformation Under Collinearity** (CPSC 4844 Final Project, Fall 2026).

## Overview

Standard Permutation Feature Importance (PFI) measures feature relevance by shuffling a single input variable and recording the resulting drop in classification accuracy. When features are collinear or redundant, neural networks rely on correlated pathways, leaving test accuracy at `100.00%` and assigning zero importance to genuinely predictive variables.

This repository evaluates **Topological Feature Importance (TFI)** across three 50-dimensional synthetic classification benchmarks embedded on concentric 3D shells with matched empirical mutual information:
1. **Torus** ($\beta_0=1, \beta_1=2, \beta_2=1$)
2. **Cylinder** ($\beta_0=1, \beta_1=1, \beta_2=0$)
3. **Sphere** ($\beta_0=1, \beta_1=0, \beta_2=1$)

For each manifold, a bottleneck MLP (`50 -> 64 -> 32 -> 3`) is trained to compress the 50D input into a 3D latent space. Vietoris–Rips persistence diagrams ($H_0, H_1, H_2$) are computed on the outer class shell ($N = 800$ subsampled points) before and after single-feature permutations, and structural shifts are quantified via $p$-Wasserstein and Bottleneck distances.

---

## Repository Structure

```text
.
├── tfi_manifolds.ipynb    # Main Jupyter notebook reproducing Tables 1–3 and 3D latent/persistence plots
├── requirements.txt       # Python package dependencies
└── README.md              # Setup and reproduction instructions
```

*(Note: All synthetic datasets are generated deterministically on the fly with `seed = 42`; no external data downloads are required.)*

---

## Installation

Create a virtual environment (Python 3.10+ recommended) and install the dependencies listed in `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproducing Results

1. Launch Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook tfi_manifolds.ipynb
   ```
2. Run all cells sequentially (`Run -> Run All Cells`).
3. **Expected Outputs:**
   * **Cell 5 (`Torus`):** Prints empirical Mutual Information verification and reproduces **Table 1**, followed by the $2 \times 4$ figure of 3D latent embeddings and Vietoris–Rips persistence diagrams.
   * **Cell 6 (`Cylinder`):** Reproduces **Table 2** and the corresponding Cylinder latent/persistence plots.
   * **Cell 7 (`Sphere`):** Reproduces **Table 3** and the corresponding Sphere latent/persistence plots.

All experiments use fixed random seeds (`np.random.seed(42)`, `torch.manual_seed(42)`, and `np.random.default_rng(42)`) so reported accuracy, mutual information, Wasserstein, and Bottleneck values match the paper tables directly.