# Efficient Neural Architecture Search via Parameter Sharing — Cài đặt từ đầu bằng PyTorch

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
[![arXiv](https://img.shields.io/badge/arXiv-1802.03268-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/1802.03268)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg?style=flat)](../LICENSE)

[English](../README.md) | **Tiếng Việt** | [中文](README_cn.md)

Repository này cung cấp bản cài đặt **Efficient Neural Architecture Search (ENAS)** từ đầu bằng PyTorch (sạch, module hóa, dễ đọc cho mức độ beginner $\rightarrow$ intermediate) dựa sát theo bài báo **["Efficient Neural Architecture Search via Parameter Sharing"](../paper/article.pdf)** (Hieu Pham, Melody Y. Guan, Barret Zoph, Quoc V. Le, Jeff Dean — *ICML 2018*), đi kèm **10 bài giảng Jupyter Notebook từng bước** xây dựng mọi thành phần từ gốc.

---

## Mục lục

- [Giới thiệu bài báo](#giới-thiệu-bài-báo)
- [Tổng quan kiến trúc ENAS](#tổng-quan-kiến-trúc-enas)
- [Cấu trúc thư mục dự án](#cấu-trúc-thư-mục-dự-án)
- [Lộ trình 10 bài giảng (Notebooks)](#lộ-trình-10-bài-giảng-notebooks)
- [Chi tiết các module mã nguồn (`src/`)](#chi-tiết-các-module-mã-nguồn-src)
- [Hướng dẫn cài đặt & chạy demo](#hướng-dẫn-cài-đặt--chạy-demo)
- [Ví dụ sử dụng nhanh](#ví-dụ-sử-dụng-nhanh)
- [Trích dẫn & Giấy phép](#trích-dẫn--giấy-phép)

---

## Giới thiệu bài báo

**"Efficient Neural Architecture Search via Parameter Sharing"** (*ICML 2018*) giải quyết nút thắt cổ chai tính toán lớn nhất của Neural Architecture Search (NAS) tiêu chuẩn — vốn phải train từng *child model* từ đầu đến hội tụ chỉ để đo độ chính xác rồi vứt bỏ toàn bộ trọng số đã học.

### Vì sao ENAS đột phá?
- **Giảm hơn 1,000× số giờ GPU:** NAS truyền thống tốn 450–800 GPU chạy nhiều ngày (32,400–500,000+ GPU-hours). Bằng cách buộc tất cả *child models* chia sẻ trọng số $\omega$ trong **một đồ thị DAG Supergraph duy nhất**, ENAS hoàn thành tìm kiếm trên **1 GPU Nvidia GTX 1080Ti trong chưa đầy 16 giờ**.
- **Linh hoạt trên nhiều miền & không gian tìm kiếm:** Áp dụng tốt cho **RNN cells** (Penn Treebank), **Macro CNN** (tìm toàn mạng) và **Micro CNN** (tìm cặp Convolutional Cell & Reduction Cell trên CIFAR-10).
- **Kết quả thực nghiệm mạnh mẽ:**
  - **Penn Treebank:** Tìm được RNN cell đạt **55.8 test perplexity** (~10 giờ search, 24M tham số), vượt xa NAS chuẩn (`62.4`) mà không dùng hậu xử lý.
  - **CIFAR-10 (Macro):** Đạt **4.23%** test error (**3.87%** khi tăng số kênh) trong ~7 giờ (giảm >50,000× GPU-hours so với NAS 2017).
  - **CIFAR-10 (Micro):** Đạt **3.54%** test error và **2.89%** với CutOut (4.6M tham số) trong ~11.5 giờ, ngang ngửa NASNet-A (`2.65%`).

File PDF gốc nằm tại [`paper/article.pdf`](../paper/article.pdf), cùng toàn bộ 8 hình vẽ gốc trích xuất tại [`paper/figures/`](../paper/figures/).

---

## Tổng quan kiến trúc ENAS

<p align="center">
  <img src="../paper/figures/figure_2_dag_search_space.png" alt="ENAS DAG Supergraph" width="380" />
</p>
<p align="center"><em>Figure 2: Toàn bộ search space biểu diễn bằng 1 DAG Supergraph; các mũi tên đỏ định nghĩa một child model chia sẻ trọng số &omega; (Pham et al., 2018).</em></p>

<p align="center">
  <img src="../paper/figures/figure_1_rnn_cell_example.png" alt="ENAS RNN Cell và Autoregressive Controller" width="760" />
</p>
<p align="center"><em>Figure 1: Ví dụ RNN cell 4 nút của ENAS (Trái: DAG; Giữa: cell; Phải: chuỗi quyết định tự hồi quy của LSTM controller).</em></p>

<p align="center">
  <img src="../paper/figures/figure_4_micro_cnn_network.png" alt="Mạng Micro CNN 3 Blocks" width="520" />
</p>
<p align="center"><em>Figure 4: Ghép 3 blocks gồm N Convolutional cells và 1 Reduction cell trong không gian tìm kiếm Micro CNN.</em></p>

<p align="center">
  <img src="../paper/figures/figure_5_micro_cell_example.png" alt="Ví dụ Micro Convolutional Cell" width="420" />
</p>
<p align="center"><em>Figure 5: Lấy mẫu một Convolutional cell 4 nút trong không gian tìm kiếm Micro.</em></p>

### Các công thức cốt lõi đã cài đặt

1. **Ước lượng Monte Carlo gradient trọng số chia sẻ với $M = 1$ (Mục 2.2, Eq. 1):**
   $$\nabla_\omega \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}[\mathcal{L}(\mathbf{m}; \omega)] \approx \frac{1}{M}\sum_{i=1}^{M}\nabla_\omega \mathcal{L}(\mathbf{m}_i, \omega)$$

2. **Huấn luyện Controller bằng REINFORCE + Moving Average Baseline (Mục 2.2):**
   $$\nabla_\theta \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}[\tilde{\mathcal{R}}] = \mathbb{E}_{\mathbf{m} \sim \pi(\mathbf{m}; \theta)}\Big[(\tilde{\mathcal{R}} - b)\,\nabla_\theta \log \pi(\mathbf{m}; \theta)\Big]$$

3. **Logit Shaping cho Controller (Mục 3.1 & 3.2):**
   $$\text{logits}_{\text{shaped}} = C \cdot \tanh\!\left(\frac{\text{logits}}{T}\right), \quad C = 2.5,\; T = 5.0$$

4. **Highway Connections trong RNN Cell (Appendix A, Eq. 2–5):**
   $$\mathbf{c}_\ell^{(t)} = \text{sigmoid}\!\left(\mathbf{h}_{j_\ell}^{(t)} \cdot \mathbf{W}_{\ell, j_\ell}^{(\mathbf{c})}\right), \quad \mathbf{h}_\ell^{(t)} = \mathbf{c}_\ell^{(t)} \otimes f_\ell\!\left(\mathbf{h}_{j_\ell}^{(t)} \cdot \mathbf{W}_{\ell, j_\ell}^{(\mathbf{h})}\right) + \left(1 - \mathbf{c}_\ell^{(t)}\right) \otimes \mathbf{h}_{j_\ell}^{(t)}$$

5. **KL Divergence áp đặt độ thưa Skip Connections ở Macro CNN (Mục 3.2):**
   $$D_{\text{KL}}(p \,\|\, \rho) = p \ln\frac{p}{\rho} + (1 - p)\ln\frac{1 - p}{1 - \rho}, \quad \rho = 0.4,\; \lambda_{\text{KL}} = 0.8$$

6. **Cosine Annealing LR với Warm Restarts (SGDR, Mục 3.2):**
   $$\eta_t = l_{\min} + \frac{1}{2}(l_{\max} - l_{\min})\left(1 + \cos\!\left(\frac{\pi \cdot t}{T_i}\right)\right), \quad T_0 = 10,\; T_{\text{mul}} = 2 \;\; (\text{5 chu kỳ} = 310\text{ epochs})$$

### Bảng siêu tham số & kết quả thực nghiệm trong Paper

| Siêu tham số / Kết quả | Penn Treebank (RNN Cell) | CIFAR-10 (Macro / Micro CNN) | Mục trong Paper |
| :--- | :--- | :--- | :---: |
| Quy mô search space | $N = 12$, 4 ops ($\approx 10^{15}$) | Macro $L = 12$ ($1.6\times 10^{29}$) / Micro $B = 7$ ($1.3\times 10^{11}$) | Sec. 2.1, 2.3, 2.4 |
| Controller LSTM | `100` hidden units, uniform `[-0.1, 0.1]` | `100` hidden units, uniform `[-0.1, 0.1]` | Sec. 2.2, 3.2, App. A |
| Optimizer của Controller | Adam `lr = 0.00035`, $T = 5.0, C = 2.5$ | Adam `lr = 0.00035`, $T = 5.0, C = 2.5$ | Sec. 3.1, 3.2 |
| Trọng số Entropy / KL | Entropy `0.0001` | Entropy `0.1`; Macro KL `0.8` ($\rho = 0.4$) | Sec. 3.1, 3.2 |
| Optimizer của $\omega$ | SGD `lr = 20.0`, clip `0.25`, $\ell_2 = 10^{-7}$ | Nesterov SGD, SGDR `0.05 → 0.001`, $\ell_2 = 10^{-4}$ | Sec. 3.1, 3.2 |
| Chi phí search (1× GTX 1080Ti) | `150` epochs (~10 giờ) | `310` epochs (~7h Macro / ~11.5h Micro) | Sec. 3.1, 3.2, Table 2 |
| Kết quả trên tập test | **55.8 PPL** (`24M` params) | Macro **3.87%** / Micro + CutOut **2.89%** (`4.6M`) | Table 1, Table 2 |

---

## Cấu trúc thư mục dự án

```text
Efficient-Neural-Architecture-Search/
├── notebook/                                                                # 10 bài giảng Jupyter Notebook từng bước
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
├── paper/                                                                   # File PDF gốc và 8 hình trích xuất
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
├── src/                                                                     # Mã nguồn PyTorch đã module hóa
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

## Lộ trình 10 bài giảng (Notebooks)

Mỗi notebook được xây dựng theo quy trình từ dưới lên (*bottom-up*):
**Ẩn dụ trực quan → Tính tay ví dụ siêu nhỏ → Python thuần từng dòng → Vòng lặp trước rồi mới sang PyTorch → Evidence trong paper → Class `nn.Module` hoàn chỉnh.**

| # | Notebook | Chủ đề | Mục Paper | Module |
| :-: | :--- | :--- | :---: | :--- |
| 1 | [Lecture 1](../notebook/Lecture_1_DAG_Supergraph_and_Parameter_Sharing.ipynb) | DAG Supergraph & Parameter Sharing | Sec. 1, 2, Fig. 2 | `src/rnn_cell.py` |
| 2 | [Lecture 2](../notebook/Lecture_2_ENAS_RNN_Cell_and_Highway_Connections.ipynb) | ENAS RNN Cell & Highway Connections | Sec. 2.1, 3.1, App. A | `src/rnn_cell.py` |
| 3 | [Lecture 3](../notebook/Lecture_3_Autoregressive_LSTM_Controller.ipynb) | Autoregressive LSTM Controller (`T=5.0, C=2.5`) | Sec. 2.2, 3.1, 3.2 | `src/controller.py` |
| 4 | [Lecture 4](../notebook/Lecture_4_REINFORCE_and_Moving_Average_Baseline.ipynb) | REINFORCE & Moving Average Baseline | Sec. 2.2, 3.1, 3.2 | `src/trainer.py` |
| 5 | [Lecture 5](../notebook/Lecture_5_Alternating_Training_and_Deriving_Architectures.ipynb) | Vòng lặp xen kẽ 2 pha ($\omega$ vs $\theta$) & Rút trích kiến trúc | Sec. 2.2, Eq. 1 | `src/trainer.py` |
| 6 | [Lecture 6](../notebook/Lecture_6_Macro_CNN_and_Stochastic_Skip_Connections.ipynb) | Macro CNN & Stochastic Skip Connections (`KL` $\rho=0.4$) | Sec. 2.3, 3.2, App. B | `src/cnn_macro.py` |
| 7 | [Lecture 7](../notebook/Lecture_7_Micro_Search_Space_Conv_and_Reduction_Cell.ipynb) | Micro Search Space: Conv Cell & Reduction Cell | Sec. 2.4, App. B, Fig. 5 | `src/cnn_micro.py` |
| 8 | [Lecture 8](../notebook/Lecture_8_Complete_ENAS_CNN_and_Cosine_LR.ipynb) | Lắp ráp Micro CNN 3 Blocks, Global Avg Pool & Cosine LR | Sec. 2.4, 3.2, Fig. 4 | `src/cnn_micro.py` |
| 9 | [Lecture 9](../notebook/Lecture_9_Ablation_Study_and_ENAS_vs_SMASH.ipynb) | Ablation Study, Local Optima & Chứng minh ENAS vs. SMASH | Sec. 3.1–3.3, 4 | — |
| 10 | [Lecture 10](../notebook/Lecture_10_Complete_ENAS_System_and_Demo.ipynb) | Hệ thống ENAS hoàn chỉnh trong `src/` & Demo End-to-End | Toàn bộ paper | `src/train_demo.py` |

---

## Chi tiết các module mã nguồn (`src/`)

- **[`src/rnn_cell.py`](../src/rnn_cell.py)**:
  - `ENASRNNCell`: RNN cell dựa trên DAG $N$ nút chia sẻ trọng số với highway gates (`Eq. 2–5`), trung bình *loose ends*, và `BatchNorm1d` ổn định pha search.
  - `ENASLanguageModel`: Bọc `ENASRNNCell` kèm *Weight Tying* giữa word embedding & softmax (Mục 3.1) và khởi tạo uniform theo Appendix A.
- **[`src/cnn_macro.py`](../src/cnn_macro.py)**:
  - `MacroENASLayer`: 6 phép toán chia sẻ theo thứ tự `ReLU → Conv → BN` + ổn định skip connection ngẫu nhiên bằng `1×1 Conv + BN + ReLU` (Appendix B).
  - `ENASMacroNetwork`: Mạng Macro CNN $L$ tầng kèm các tầng pooling cố định, Global Average Pooling và He initialization.
- **[`src/cnn_micro.py`](../src/cnn_micro.py)**:
  - `DoubleSepConv` & `FactorizedReduce`: Separable convolution áp dụng 2 lần (Appendix B) và giảm chiều `stride = 2` không mất pixel.
  - `ENASMicroCell` & `ENASMicroNetwork`: Normal/Reduction cells $B$ nút ghép qua 3 blocks (Figure 4) kèm Global Average Pooling và He initialization.
- **[`src/controller.py`](../src/controller.py)**:
  - `ENASRNNController`, `ENASMacroController` (có KL divergence theo $\rho = 0.4$) và `ENASMicroController` (sample Reduction Cell có điều kiện theo Normal Cell qua $2(B - 2)$ khối).
- **[`src/trainer.py`](../src/trainer.py)**:
  - `ControllerTrainer`: REINFORCE + EMA baseline + entropy bonus + KL sparsity penalty tùy chọn.
  - `ENASSearcher`: Pha 1 (train $\omega$ với $M = 1$) xen kẽ Pha 2 (train $\theta$ trên validation minibatch) và hàm `derive_architecture`.
- **[`src/train_demo.py`](../src/train_demo.py)**:
  - `run_rnn_enas_demo` & `run_micro_cnn_enas_demo`: Hai demo tự chạy trên CPU kiểm chứng đủ quy trình search → derive → re-train from scratch.

---

## Hướng dẫn cài đặt & chạy demo

### 1. Clone repository
```bash
git clone https://github.com/hoangquan-ai/Efficient-Neural-Architecture-Search.git
cd Efficient-Neural-Architecture-Search
```

### 2. Tạo môi trường ảo và cài thư viện
```bash
python3 -m venv .venv
source .venv/bin/activate   # Trên Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Chạy demo ENAS end-to-end
```bash
python src/train_demo.py
```
Script sẽ chạy cả demo **ENAS RNN Cell** (search → derive → re-train từ đầu bỏ BatchNorm search) và **ENAS Micro CNN** (search với Nesterov SGD + SGDR → derive cặp Normal & Reduction cells) trên dữ liệu tổng hợp gọn nhẹ chạy nhanh trên CPU.

### 4. Học theo 10 Jupyter Notebooks
Mở lần lượt các notebook trong [`notebook/`](../notebook/) bằng Jupyter hoặc VS Code từ `Lecture_1_DAG_Supergraph_and_Parameter_Sharing.ipynb` đến `Lecture_10_Complete_ENAS_System_and_Demo.ipynb`.

---

## Ví dụ sử dụng nhanh

```python
import sys
sys.path.append("src")

import torch
from cnn_micro import ENASMicroNetwork
from controller import ENASMicroController

# Khởi tạo Micro CNN Supergraph và Autoregressive Controller
model = ENASMicroNetwork(num_classes=10, init_channels=16, num_normal_per_block=2, num_nodes=4)
controller = ENASMicroController(num_nodes=4, lstm_size=100, temperature=5.0, tanh_const=2.5)

# Lấy mẫu một cặp (Normal Cell, Reduction Cell) từ Controller
arch, total_log_prob, total_entropy = controller()

# Chạy forward trên 1 batch ảnh kích thước CIFAR-10
images = torch.randn(4, 3, 32, 32)
logits = model(images, arch)
print(logits.shape)  # torch.Size([4, 10])
```

---

## Trích dẫn & Giấy phép

Nếu bạn trích dẫn bài báo gốc:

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

Dự án này sử dụng giấy phép **MIT License** — xem chi tiết tại [`LICENSE`](../LICENSE).
