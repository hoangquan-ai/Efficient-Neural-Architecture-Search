# Efficient Neural Architecture Search via Parameter Sharing — 从零开始的 PyTorch 实现

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
[![arXiv](https://img.shields.io/badge/arXiv-1802.03268-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/1802.03268)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg?style=flat)](../LICENSE)

[English](../README.md) | [Tiếng Việt](README_vi.md) | **中文**

本项目提供了经典论文 **["Efficient Neural Architecture Search via Parameter Sharing"](../paper/article.pdf)**（Hieu Pham, Melody Y. Guan, Barret Zoph, Quoc V. Le, Jeff Dean — *ICML 2018*）中 **ENAS** 框架的清晰、模块化 PyTorch 从零实现（适合初学至进阶水平），并配套 **10 节循序渐进的 Jupyter Notebook 交互式教程**，帮助你透彻理解每一个组件的数学原理与内部机制。

---

## 目录

- [论文简介](#论文简介)
- [架构总览](#架构总览)
- [项目结构](#项目结构)
- [10 节课程学习路径](#10-节课程学习路径)
- [源码模块说明（`src/`）](#源码模块说明src)
- [安装与运行](#安装与运行)
- [快速使用示例](#快速使用示例)
- [引用与许可证](#引用与许可证)

---

## 论文简介

**"Efficient Neural Architecture Search via Parameter Sharing"**（*ICML 2018*）直击标准神经网络架构搜索（NAS）的核心计算瓶颈——每采样一个子模型（*child model*）都要从头训练至收敛以评估准确率，随后丢弃全部训练权重。

### 为什么选择 ENAS？
- **GPU 时长降低超过 1,000 倍：** 标准 NAS 往往需要 450–800 张 GPU 连续运行数天（32,400–500,000+ GPU 小时）。ENAS 将整个搜索空间表示为单个**有向无环图（DAG）超图**并强制所有子模型共享参数 `ω`，仅需 **单张 Nvidia GTX 1080Ti GPU 且不到 16 小时**即可完成搜索。
- **跨领域与多搜索空间适用：** 同时支持用于语言建模的 **RNN Cell**（Penn Treebank）、搜索整网的 **Macro CNN**，以及搜索可复用卷积/降维单元的 **Micro CNN**（CIFAR-10）。
- **出色的实验效果：**
  - **Penn Treebank：** 在约 10 小时内发现测试困惑度（Test PPL）为 **55.8** 的 RNN 单元（24M 参数），无需后处理即显著优于标准 NAS（62.4）。
  - **CIFAR-10（Macro）：** 约 7 小时达到 **4.23%** 测试错误率（增加通道后为 **3.87%**），相比 2017 年 NAS 减少超过 50,000 倍 GPU 小时。
  - **CIFAR-10（Micro）：** 约 11.5 小时达到 **3.54%** 错误率，结合 CutOut 后达到 **2.89%**（4.6M 参数），与 NASNet-A（2.65%）旗鼓相当。

原版论文 PDF 位于 [`paper/article.pdf`](../paper/article.pdf)，裁剪提取的全部 8 张原版插图位于 [`paper/figures/`](../paper/figures/)。

---

## 架构总览

<p align="center">
  <img src="../paper/figures/figure_2_dag_search_space.png" alt="ENAS DAG 超图" width="380" />
</p>
<p align="center"><em>Figure 2: 整个搜索空间表示为单个 DAG 超图；红色箭头定义了共享参数 &omega; 的一个采样架构（Pham et al., 2018）。</em></p>

<p align="center">
  <img src="../paper/figures/figure_1_rnn_cell_example.png" alt="ENAS RNN 单元与自回归控制器" width="760" />
</p>
<p align="center"><em>Figure 1: 4 节点 ENAS RNN 单元示例（左：计算 DAG；中：RNN 单元；右：自回归 LSTM 控制器输出）。</em></p>

<p align="center">
  <img src="../paper/figures/figure_4_micro_cnn_network.png" alt="Micro CNN 三阶段堆叠网络" width="520" />
</p>
<p align="center"><em>Figure 4: 在 Micro CNN 搜索空间中堆叠 3 个包含 N 个卷积单元与 1 个降维单元的模块。</em></p>

<p align="center">
  <img src="../paper/figures/figure_5_micro_cell_example.png" alt="Micro 卷积单元采样示例" width="420" />
</p>
<p align="center"><em>Figure 5: Micro 搜索空间中 4 节点卷积单元的采样流程。</em></p>

### 核心公式实现

**1. 共享权重蒙特卡洛梯度估计（`M = 1`，第 2.2 节 Eq. 1）：**

```math
\nabla_{\omega} \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}[\mathcal{L}(\mathbf{m}; \omega)] \approx \frac{1}{M} \sum_{i=1}^{M} \nabla_{\omega} \mathcal{L}(\mathbf{m}_{i}, \omega)
```

**2. 基于 REINFORCE 与滑动平均基线的控制器训练（第 2.2 节）：**

```math
\nabla_{\theta} \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}[\tilde{\mathcal{R}}] = \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}\Big[(\tilde{\mathcal{R}} - b)\,\nabla_{\theta} \log \pi(\mathbf{m}; \theta)\Big]
```

**3. 控制器 Logit Shaping（第 3.1 & 3.2 节）：**

```math
\text{logits}_{\text{shaped}} = C \cdot \tanh\left(\frac{\text{logits}}{T}\right), \quad C = 2.5, \quad T = 5.0
```

**4. RNN 单元高速连接（Highway Connections，附录 A Eq. 2–5）：**

```math
\mathbf{c}_{\ell}^{(t)} = \text{sigmoid}\left(\mathbf{h}_{j_{\ell}}^{(t)} \cdot \mathbf{W}_{\ell, j_{\ell}}^{(\mathbf{c})}\right)
```

```math
\mathbf{h}_{\ell}^{(t)} = \mathbf{c}_{\ell}^{(t)} \otimes f_{\ell}\left(\mathbf{h}_{j_{\ell}}^{(t)} \cdot \mathbf{W}_{\ell, j_{\ell}}^{(\mathbf{h})}\right) + \left(1 - \mathbf{c}_{\ell}^{(t)}\right) \otimes \mathbf{h}_{j_{\ell}}^{(t)}
```

**5. Macro CNN 跳跃连接稀疏性 KL 惩罚（第 3.2 节）：**

```math
D_{\text{KL}}(p \,\Vert\, \rho) = p \ln\frac{p}{\rho} + (1 - p)\ln\frac{1 - p}{1 - \rho}, \quad \rho = 0.4, \quad \lambda_{\text{KL}} = 0.8
```

**6. 带热重启的余弦退火学习率（SGDR，第 3.2 节）：**

```math
\eta_{t} = l_{\min} + \frac{1}{2}(l_{\max} - l_{\min})\left(1 + \cos\left(\frac{\pi \cdot t}{T_{i}}\right)\right), \quad T_{0} = 10, \quad T_{\text{mul}} = 2 \quad (5\text{ 个周期} = 310\text{ epochs})
```

### 论文超参数与实验指标汇总

| 超参数 / 实验结果 | Penn Treebank（RNN Cell） | CIFAR-10（Macro / Micro CNN） | 论文章节 |
| :--- | :--- | :--- | :---: |
| 搜索空间规模 | `N = 12`，4 种激活（≈ 10¹⁵） | Macro `L = 12`（1.6 × 10²⁹）/ Micro `B = 7`（1.3 × 10¹¹） | Sec. 2.1, 2.3, 2.4 |
| 控制器 LSTM | `100` 隐藏单元，均匀初始化 `[-0.1, 0.1]` | `100` 隐藏单元，均匀初始化 `[-0.1, 0.1]` | Sec. 2.2, 3.2, App. A |
| 控制器优化器 | Adam `lr = 0.00035`，`T = 5.0, C = 2.5` | Adam `lr = 0.00035`，`T = 5.0, C = 2.5` | Sec. 3.1, 3.2 |
| 熵奖励 / KL 权重 | Entropy `0.0001` | Entropy `0.1`；Macro KL `0.8`（`ρ = 0.4`） | Sec. 3.1, 3.2 |
| 共享参数 `ω` 优化器 | SGD `lr = 20.0`，梯度裁剪 `0.25`，`L2 = 1e-7` | Nesterov SGD，SGDR `0.05 → 0.001`，`L2 = 1e-4` | Sec. 3.1, 3.2 |
| 搜索成本（1× GTX 1080Ti） | `150` epochs（约 10 小时） | `310` epochs（Macro 约 7h / Micro 约 11.5h） | Sec. 3.1, 3.2, Table 2 |
| 论文报告测试指标 | **55.8 PPL**（`24M` 参数） | Macro **3.87%** / Micro + CutOut **2.89%**（`4.6M`） | Table 1, Table 2 |

---

## 项目结构

```text
Efficient-Neural-Architecture-Search/
├── notebook/                                                                # 10 节交互式 Jupyter Notebook 教程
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
├── paper/                                                                   # 原版论文 PDF 与提取插图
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
├── src/                                                                     # 模块化 PyTorch 源码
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

## 10 节课程学习路径

每节教程均遵循自底向上（*bottom-up*）的教学流程：
**直观类比 → 微型手算示例 → 逐行纯 Python → 先写循环再转 PyTorch → 论文依据 → 完整 `nn.Module` 类。**

| # | Notebook | 主题 | 论文章节 | 对应模块 |
| :-: | :--- | :--- | :---: | :--- |
| 1 | [Lecture 1](../notebook/Lecture_1_DAG_Supergraph_and_Parameter_Sharing.ipynb) | DAG 超图与参数共享（Parameter Sharing） | Sec. 1, 2, Fig. 2 | `src/rnn_cell.py` |
| 2 | [Lecture 2](../notebook/Lecture_2_ENAS_RNN_Cell_and_Highway_Connections.ipynb) | ENAS RNN 单元与高速连接（Highway Connections） | Sec. 2.1, 3.1, App. A | `src/rnn_cell.py` |
| 3 | [Lecture 3](../notebook/Lecture_3_Autoregressive_LSTM_Controller.ipynb) | 自回归 LSTM 控制器（`T=5.0, C=2.5`） | Sec. 2.2, 3.1, 3.2 | `src/controller.py` |
| 4 | [Lecture 4](../notebook/Lecture_4_REINFORCE_and_Moving_Average_Baseline.ipynb) | REINFORCE 与滑动平均基线 | Sec. 2.2, 3.1, 3.2 | `src/trainer.py` |
| 5 | [Lecture 5](../notebook/Lecture_5_Alternating_Training_and_Deriving_Architectures.ipynb) | 两阶段交替训练（`ω` 与 `θ`）及架构导出 | Sec. 2.2, Eq. 1 | `src/trainer.py` |
| 6 | [Lecture 6](../notebook/Lecture_6_Macro_CNN_and_Stochastic_Skip_Connections.ipynb) | Macro CNN 与随机跳跃连接（KL `ρ = 0.4`） | Sec. 2.3, 3.2, App. B | `src/cnn_macro.py` |
| 7 | [Lecture 7](../notebook/Lecture_7_Micro_Search_Space_Conv_and_Reduction_Cell.ipynb) | Micro 搜索空间：卷积单元与降维单元 | Sec. 2.4, App. B, Fig. 5 | `src/cnn_micro.py` |
| 8 | [Lecture 8](../notebook/Lecture_8_Complete_ENAS_CNN_and_Cosine_LR.ipynb) | 完整三阶段 Micro CNN、全局平均池化与余弦退火 | Sec. 2.4, 3.2, Fig. 4 | `src/cnn_micro.py` |
| 9 | [Lecture 9](../notebook/Lecture_9_Ablation_Study_and_ENAS_vs_SMASH.ipynb) | 消融实验、局部最优与 ENAS vs. SMASH 低秩瓶颈证明 | Sec. 3.1–3.3, 4 | — |
| 10 | [Lecture 10](../notebook/Lecture_10_Complete_ENAS_System_and_Demo.ipynb) | `src/` 完整系统集成与端到端演示 | 全文 | `src/train_demo.py` |

---

## 源码模块说明（`src/`）

- **[`src/rnn_cell.py`](../src/rnn_cell.py)**：
  - `ENASRNNCell`：共享权重的 `N` 节点 DAG 循环单元，包含高速门控（`Eq. 2–5`）、自由端均值输出与可选的搜索期 `BatchNorm1d`。
  - `ENASLanguageModel`：封装 `ENASRNNCell`，支持词嵌入与输出层权重绑定（Weight Tying，第 3.1 节）及附录 A 均匀初始化。
- **[`src/cnn_macro.py`](../src/cnn_macro.py)**：
  - `MacroENASLayer`：6 种共享算子（`ReLU → Conv → BN` 顺序）及基于 `1×1 Conv + BN + ReLU` 的随机跳跃连接稳定机制（附录 B）。
  - `ENASMacroNetwork`：完整 `L` 层 Macro CNN，包含固定池化阶段、全局平均池化与 He 初始化。
- **[`src/cnn_micro.py`](../src/cnn_micro.py)**：
  - `DoubleSepConv` 与 `FactorizedReduce`：双重深度可分离卷积（附录 B）及步长为 2 的分解降维模块。
  - `ENASMicroCell` 与 `ENASMicroNetwork`：3 阶段堆叠的 `B` 节点卷积/降维单元网络（Figure 4），含全局平均池化与 He 初始化。
- **[`src/controller.py`](../src/controller.py)**：
  - `ENASRNNController`、`ENASMacroController`（含针对 `ρ = 0.4` 的 KL 稀疏性项）及 `ENASMicroController`（经 `2(B - 2)` 步条件采样卷积与降维单元）。
- **[`src/trainer.py`](../src/trainer.py)**：
  - `ControllerTrainer`：REINFORCE + 指数滑动平均基线 + 熵奖励 + 可选 KL 稀疏惩罚。
  - `ENASSearcher`：交替执行阶段 1（`M = 1` 训练 `ω`）与阶段 2（在验证集小批次上训练 `θ`），以及 `derive_architecture`。
- **[`src/train_demo.py`](../src/train_demo.py)**：
  - `run_rnn_enas_demo` 与 `run_micro_cnn_enas_demo`：可在 CPU 上快速运行的端到端演示，覆盖搜索、架构导出与从头重训。

---

## 安装与运行

### 1. 克隆仓库
```bash
git clone https://github.com/hoangquan-ai/Efficient-Neural-Architecture-Search.git
cd Efficient-Neural-Architecture-Search
```

### 2. 创建虚拟环境并安装依赖
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. 运行端到端 ENAS 演示
```bash
python src/train_demo.py
```
该脚本将在轻量级合成数据集上依次运行 **ENAS RNN Cell** 演示（搜索 → 导出 → 去除搜索期 BatchNorm 从头重训）和 **ENAS Micro CNN** 演示（Nesterov SGD + SGDR 搜索 → 导出卷积与降维单元）。

### 4. 按顺序学习 10 节 Notebook 教程
在 Jupyter 或 VS Code 中打开 [`notebook/`](../notebook/) 目录下的教程，从 `Lecture_1_DAG_Supergraph_and_Parameter_Sharing.ipynb` 学至 `Lecture_10_Complete_ENAS_System_and_Demo.ipynb`。

---

## 快速使用示例

```python
import sys
sys.path.append("src")

import torch
from cnn_micro import ENASMicroNetwork
from controller import ENASMicroController

# 实例化 Micro CNN 超图与自回归控制器
model = ENASMicroNetwork(num_classes=10, init_channels=16, num_normal_per_block=2, num_nodes=4)
controller = ENASMicroController(num_nodes=4, lstm_size=100, temperature=5.0, tanh_const=2.5)

# 从控制器采样一对 (Normal Cell, Reduction Cell)
arch, total_log_prob, total_entropy = controller()

# 在 CIFAR-10 尺寸的图像批次上前向传播
images = torch.randn(4, 3, 32, 32)
logits = model(images, arch)
print(logits.shape)  # torch.Size([4, 10])
```

---

## 引用与许可证

如引用原论文，请使用以下 BibTeX：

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

本项目采用 **MIT 许可证** — 详见 [`LICENSE`](../LICENSE)。
