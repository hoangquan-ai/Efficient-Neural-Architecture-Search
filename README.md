# Efficient Neural Architecture Search via Parameter Sharing

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
[![arXiv](https://img.shields.io/badge/arXiv-1802.03268-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/1802.03268)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg?style=flat)](LICENSE)

**English** | [Tiếng Việt](readme/README_vi.md) | [中文](readme/README_cn.md)

A clean, modular, beginner-to-intermediate PyTorch implementation of **Efficient Neural Architecture Search (ENAS)** from the paper **["Efficient Neural Architecture Search via Parameter Sharing"](paper/article.pdf)** (Hieu Pham, Melody Y. Guan, Barret Zoph, Quoc V. Le, Jeff Dean — *ICML 2018*), accompanied by **10 step-by-step Jupyter Notebook lectures** that build every component from the ground up.

---

## Table of Contents

- [About the Paper](#about-the-paper)
- [Architecture Overview](#architecture-overview)
- [Repository Structure](#repository-structure)
- [10-Lecture Learning Path](#10-lecture-learning-path)
- [Source Code Modules (`src/`)](#source-code-modules-src)
- [Getting Started](#getting-started)
- [Quick Usage](#quick-usage)
- [Citation & License](#citation--license)

---

## About the Paper

**"Efficient Neural Architecture Search via Parameter Sharing"** (*ICML 2018*) resolves the main computational bottleneck of standard Neural Architecture Search (NAS) — training every sampled child model from scratch to convergence only to discard all of its trained weights.

### Why ENAS?
- **>1,000× Reduction in GPU-Hours:** Standard NAS requires 450–800 GPUs for days (32,400–500,000+ GPU-hours). By forcing all child models to share parameters `ω` inside a single **Directed Acyclic Graph (DAG)** supergraph, ENAS finishes search on a **single Nvidia GTX 1080Ti GPU in under 16 hours**.
- **Flexible Across Domains & Search Spaces:** Supports **RNN cells** for language modeling (Penn Treebank), **Macro CNNs** searching entire networks, and **Micro CNNs** searching repeatable Convolutional & Reduction cells (CIFAR-10).
- **Strong Empirical Results:**
  - **Penn Treebank:** Discovers an RNN cell achieving **55.8 test perplexity** (~10h search, 24M params), outperforming standard NAS (62.4) without post-training processing.
  - **CIFAR-10 (Macro):** Reaches **4.23%** test error (**3.87%** with more channels) in ~7h (>50,000× fewer GPU-hours than NAS 2017).
  - **CIFAR-10 (Micro):** Reaches **3.54%** test error and **2.89%** with CutOut (4.6M params) in ~11.5h, on par with NASNet-A (2.65%).

The original PDF is included at [`paper/article.pdf`](paper/article.pdf), along with all 8 extracted original figures in [`paper/figures/`](paper/figures/).

---

## Architecture Overview

<p align="center">
  <img src="paper/figures/figure_2_dag_search_space.png" alt="ENAS DAG Supergraph" width="380" />
</p>
<p align="center"><em>Figure 2: The entire search space represented as one DAG supergraph; red arrows define a sampled child model sharing weights &omega; (Pham et al., 2018).</em></p>

<p align="center">
  <img src="paper/figures/figure_1_rnn_cell_example.png" alt="ENAS RNN Cell and Autoregressive Controller" width="760" />
</p>
<p align="center"><em>Figure 1: An example 4-node ENAS RNN cell (Left: DAG; Middle: cell; Right: autoregressive LSTM controller decisions).</em></p>

<p align="center">
  <img src="paper/figures/figure_4_micro_cnn_network.png" alt="Micro CNN 3-Block Network" width="520" />
</p>
<p align="center"><em>Figure 4: Stacking 3 blocks of N Convolutional cells and 1 Reduction cell in the Micro CNN search space.</em></p>

<p align="center">
  <img src="paper/figures/figure_5_micro_cell_example.png" alt="Micro Convolutional Cell Example" width="420" />
</p>
<p align="center"><em>Figure 5: Sampling a 4-node Convolutional cell in the Micro search space.</em></p>

### Core Equations Implemented

**1. Shared-Weight Monte Carlo Gradient with `M = 1` (Section 2.2, Eq. 1):**

```math
\nabla_{\omega} \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}[\mathcal{L}(\mathbf{m}; \omega)] \approx \frac{1}{M} \sum_{i=1}^{M} \nabla_{\omega} \mathcal{L}(\mathbf{m}_{i}, \omega)
```

**2. Controller Policy Gradient via REINFORCE + Moving Average Baseline (Section 2.2):**

```math
\nabla_{\theta} \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}[\tilde{\mathcal{R}}] = \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}\Big[(\tilde{\mathcal{R}} - b)\,\nabla_{\theta} \log \pi(\mathbf{m}; \theta)\Big]
```

**3. Controller Logit Shaping (Section 3.1 & 3.2):**

```math
\text{logits}_{\text{shaped}} = C \cdot \tanh\left(\frac{\text{logits}}{T}\right), \quad C = 2.5, \quad T = 5.0
```

**4. RNN Cell Highway Connections (Appendix A, Eq. 2–5):**

```math
\mathbf{c}_{\ell}^{(t)} = \text{sigmoid}\left(\mathbf{h}_{j_{\ell}}^{(t)} \cdot \mathbf{W}_{\ell, j_{\ell}}^{(\mathbf{c})}\right)
```

```math
\mathbf{h}_{\ell}^{(t)} = \mathbf{c}_{\ell}^{(t)} \otimes f_{\ell}\left(\mathbf{h}_{j_{\ell}}^{(t)} \cdot \mathbf{W}_{\ell, j_{\ell}}^{(\mathbf{h})}\right) + \left(1 - \mathbf{c}_{\ell}^{(t)}\right) \otimes \mathbf{h}_{j_{\ell}}^{(t)}
```

**5. Macro CNN Skip-Connection Sparsity Penalty (Section 3.2):**

```math
D_{\text{KL}}(p \,\Vert\, \rho) = p \ln\frac{p}{\rho} + (1 - p)\ln\frac{1 - p}{1 - \rho}, \quad \rho = 0.4, \quad \lambda_{\text{KL}} = 0.8
```

**6. Cosine Annealing LR with Warm Restarts (SGDR, Section 3.2):**

```math
\eta_{t} = l_{\min} + \frac{1}{2}(l_{\max} - l_{\min})\left(1 + \cos\left(\frac{\pi \cdot t}{T_{i}}\right)\right), \quad T_{0} = 10, \quad T_{\text{mul}} = 2 \quad (5\text{ cycles} = 310\text{ epochs})
```

### Paper Hyperparameters & Reported Benchmarks

| Hyperparameter / Result | Penn Treebank (RNN Cell) | CIFAR-10 (Macro / Micro CNN) | Paper Section |
| :--- | :--- | :--- | :---: |
| Search space size | `N = 12`, 4 ops (≈ 10¹⁵) | Macro `L = 12` (1.6 × 10²⁹) / Micro `B = 7` (1.3 × 10¹¹) | Sec. 2.1, 2.3, 2.4 |
| Controller LSTM | `100` hidden units, uniform `[-0.1, 0.1]` | `100` hidden units, uniform `[-0.1, 0.1]` | Sec. 2.2, 3.2, App. A |
| Controller optimizer | Adam `lr = 0.00035`, `T = 5.0, C = 2.5` | Adam `lr = 0.00035`, `T = 5.0, C = 2.5` | Sec. 3.1, 3.2 |
| Entropy / KL weight | Entropy `0.0001` | Entropy `0.1`; Macro KL `0.8` (`ρ = 0.4`) | Sec. 3.1, 3.2 |
| Shared `ω` optimizer | SGD `lr = 20.0`, clip `0.25`, `L2 = 1e-7` | Nesterov SGD, SGDR `0.05 → 0.001`, `L2 = 1e-4` | Sec. 3.1, 3.2 |
| Search cost (1× GTX 1080Ti) | `150` epochs (~10 hours) | `310` epochs (~7h Macro / ~11.5h Micro) | Sec. 3.1, 3.2, Table 2 |
| Reported test performance | **55.8 PPL** (`24M` params) | Macro **3.87%** / Micro + CutOut **2.89%** (`4.6M`) | Table 1, Table 2 |

---

## Repository Structure

```text
Efficient-Neural-Architecture-Search/
├── notebook/                                                                # 10 step-by-step interactive lectures
│   ├── Lecture_1_DAG_Supergraph_and_Parameter_Sharing.ipynb
│   ├── Lecture_2_ENAS_RNN_Cell_and_Highway_Connections.ipynb
│   ├── Lecture_3_Autoregressive_LSTM_Controller.ipynb
│   ├── Lecture_4_REINFORCE_and_Moving_Average_Baseline.ipynb
│   ├── Lecture_5_Alternating_Training_and_Deriving_Architectures.ipynb
│   ├── Lecture_6_Macro_CNN_and_Stochastic_Skip_Connections.ipynb
│   ├── Lecture_7_Micro_Search_Space_Conv_and_Reduction_Cell.ipynb
│   ├── Lecture_8_Complete_ENAS_CNN_and_Cosine_LR.ipynb
│   ├── Lecture_9_Ablation_Study_and_ENAS_vs_SMASH.ipynb
│   └── Lecture_10_Complete_ENAS_System_and_Demo.ipynb
├── paper/                                                                   # Original paper PDF and extracted figures
│   ├── article.pdf
│   └── figures/
│       ├── figure_1_rnn_cell_example.png
│       ├── figure_2_dag_search_space.png
│       ├── figure_3_macro_cnn_example.png
│       ├── figure_4_micro_cnn_network.png
│       ├── figure_5_micro_cell_example.png
│       ├── figure_6_discovered_rnn_cell.png
│       ├── figure_7_discovered_macro_cnn.png
│       └── figure_8_discovered_micro_cells.png
├── readme/
│   ├── README_cn.md
│   └── README_vi.md
├── src/                                                                     # Modular PyTorch implementation
│   ├── rnn_cell.py
│   ├── cnn_macro.py
│   ├── cnn_micro.py
│   ├── controller.py
│   ├── trainer.py
│   └── train_demo.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 10-Lecture Learning Path

Each notebook builds bottom-up from first principles:
**Everyday intuition → Hand-calculated toy example → Line-by-line Python → Plain loops before PyTorch → Paper evidence → Clean `nn.Module`.**

| # | Notebook | Topic | Paper Section | Module |
| :-: | :--- | :--- | :---: | :--- |
| 1 | [Lecture 1](notebook/Lecture_1_DAG_Supergraph_and_Parameter_Sharing.ipynb) | DAG Supergraph & Parameter Sharing | Sec. 1, 2, Fig. 2 | `src/rnn_cell.py` |
| 2 | [Lecture 2](notebook/Lecture_2_ENAS_RNN_Cell_and_Highway_Connections.ipynb) | ENAS RNN Cell & Highway Connections | Sec. 2.1, 3.1, App. A | `src/rnn_cell.py` |
| 3 | [Lecture 3](notebook/Lecture_3_Autoregressive_LSTM_Controller.ipynb) | Autoregressive LSTM Controller (`T=5.0, C=2.5`) | Sec. 2.2, 3.1, 3.2 | `src/controller.py` |
| 4 | [Lecture 4](notebook/Lecture_4_REINFORCE_and_Moving_Average_Baseline.ipynb) | REINFORCE & Moving Average Baseline | Sec. 2.2, 3.1, 3.2 | `src/trainer.py` |
| 5 | [Lecture 5](notebook/Lecture_5_Alternating_Training_and_Deriving_Architectures.ipynb) | Alternating 2-Phase Training (`ω` vs `θ`) & Derivation | Sec. 2.2, Eq. 1 | `src/trainer.py` |
| 6 | [Lecture 6](notebook/Lecture_6_Macro_CNN_and_Stochastic_Skip_Connections.ipynb) | Macro CNN & Stochastic Skip Connections (KL `ρ = 0.4`) | Sec. 2.3, 3.2, App. B | `src/cnn_macro.py` |
| 7 | [Lecture 7](notebook/Lecture_7_Micro_Search_Space_Conv_and_Reduction_Cell.ipynb) | Micro Search Space: Conv Cell & Reduction Cell | Sec. 2.4, App. B, Fig. 5 | `src/cnn_micro.py` |
| 8 | [Lecture 8](notebook/Lecture_8_Complete_ENAS_CNN_and_Cosine_LR.ipynb) | Complete 3-Block Micro CNN, Global Avg Pool & Cosine LR | Sec. 2.4, 3.2, Fig. 4 | `src/cnn_micro.py` |
| 9 | [Lecture 9](notebook/Lecture_9_Ablation_Study_and_ENAS_vs_SMASH.ipynb) | Ablation Study, Local Optima & ENAS vs. SMASH Low-Rank Proof | Sec. 3.1–3.3, 4 | — |
| 10 | [Lecture 10](notebook/Lecture_10_Complete_ENAS_System_and_Demo.ipynb) | Complete ENAS System in `src/` & End-to-End Demo | All sections | `src/train_demo.py` |

---

## Source Code Modules (`src/`)

- **[`src/rnn_cell.py`](src/rnn_cell.py)**:
  - `ENASRNNCell`: Shared-weight `N`-node DAG recurrent cell with highway gates (`Eq. 2–5`), loose-end averaging, and optional search-phase `BatchNorm1d`.
  - `ENASLanguageModel`: Wraps `ENASRNNCell` with word-embedding/softmax weight tying (Section 3.1) and Appendix A uniform initialization.
- **[`src/cnn_macro.py`](src/cnn_macro.py)**:
  - `MacroENASLayer`: 6 shared operations in `ReLU → Conv → BN` order + stochastic skip-connection stabilization via `1×1 Conv + BN + ReLU` (Appendix B).
  - `ENASMacroNetwork`: Full `L`-layer Macro CNN with pooling stages, Global Average Pooling, and He initialization.
- **[`src/cnn_micro.py`](src/cnn_micro.py)**:
  - `DoubleSepConv` & `FactorizedReduce`: Double depthwise-separable convolutions (Appendix B) and stride-2 factorized reduction.
  - `ENASMicroCell` & `ENASMicroNetwork`: `B`-node Normal/Reduction cells stacked across 3 blocks (Figure 4) with Global Average Pooling and He initialization.
- **[`src/controller.py`](src/controller.py)**:
  - `ENASRNNController`, `ENASMacroController` (including skip KL divergence w.r.t. `ρ = 0.4`), and `ENASMicroController` (conditioned Reduction Cell sampling over `2(B - 2)` blocks).
- **[`src/trainer.py`](src/trainer.py)**:
  - `ControllerTrainer`: REINFORCE + exponential moving average baseline + entropy bonus + optional KL sparsity penalty.
  - `ENASSearcher`: Alternating Phase 1 (train `ω` with `M = 1`) & Phase 2 (train `θ` on validation minibatches), plus `derive_architecture`.
- **[`src/train_demo.py`](src/train_demo.py)**:
  - `run_rnn_enas_demo` & `run_micro_cnn_enas_demo`: Self-contained CPU-friendly demos running full search, architecture derivation, and re-training from scratch.

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/hoangquan-ai/Efficient-Neural-Architecture-Search.git
cd Efficient-Neural-Architecture-Search
```

### 2. Create a virtual environment and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the end-to-end ENAS demo
```bash
python src/train_demo.py
```
This runs both the **ENAS RNN Cell** demo (search → derive → re-train from scratch without search BatchNorm) and the **ENAS Micro CNN** demo (search with Nesterov SGD + SGDR → derive Normal & Reduction cells) on synthetic CPU-friendly datasets.

### 4. Follow the interactive notebooks
Open any notebook in [`notebook/`](notebook/) with Jupyter or VS Code, starting from `Lecture_1_DAG_Supergraph_and_Parameter_Sharing.ipynb` through `Lecture_10_Complete_ENAS_System_and_Demo.ipynb`.

---

## Quick Usage

```python
import sys
sys.path.append("src")

import torch
from cnn_micro import ENASMicroNetwork
from controller import ENASMicroController

# Instantiate the shared Micro CNN supergraph and its autoregressive controller
model = ENASMicroNetwork(num_classes=10, init_channels=16, num_normal_per_block=2, num_nodes=4)
controller = ENASMicroController(num_nodes=4, lstm_size=100, temperature=5.0, tanh_const=2.5)

# Sample a (Normal Cell, Reduction Cell) pair from the controller
arch, total_log_prob, total_entropy = controller()

# Forward pass on a batch of CIFAR-10 sized images
images = torch.randn(4, 3, 32, 32)
logits = model(images, arch)
print(logits.shape)  # torch.Size([4, 10])
```

---

## Citation & License

If you reference the original paper:

```bibtex
@inproceedings{pham2018efficient,
  title     = {Efficient Neural Architecture Search via Parameter Sharing},
  author    = {Pham, Hieu and Guan, Melody Y. and Zoph, Barret and Le, Quoc V. and Dean, Jeff},
  booktitle = {Proceedings of the 35th International Conference on Machine Learning (ICML)},
  volume    = {80},
  pages     = {4095--4104},
  year      = {2018}
}
```

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.
