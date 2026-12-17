"""
ENAS Micro Search Space: Convolutional Cell, Reduction Cell & 3-Block Network.

Paper references:
- Section 2.4 (Designing Convolutional Cells), Figure 4 & Figure 5
- Section 3.2 (CIFAR-10 Micro Search Space, He Initialization)
- Appendix B (Double Separable Convolutions, Global Average Pooling)
"""

import torch
import torch.nn as nn

MICRO_OPS = [
    "identity",
    "sep_conv_3x3",
    "sep_conv_5x5",
    "avg_pool_3x3",
    "max_pool_3x3",
]


class DoubleSepConv(nn.Module):
    """Depthwise-separable convolution applied twice in ReLU-Conv-BN order (Appendix B)."""

    def __init__(self, channels, kernel_size, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size, stride=stride, padding=padding, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size, stride=1, padding=padding, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return self.net(x)


class FactorizedReduce(nn.Module):
    """Stride-2 identity reduction using two offset 1x1 conv paths to preserve all spatial pixels."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.relu = nn.ReLU()
        c_half = c_out // 2
        self.conv_1 = nn.Conv2d(c_in, c_half, kernel_size=1, stride=2, bias=False)
        self.conv_2 = nn.Conv2d(c_in, c_out - c_half, kernel_size=1, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x):
        # x: (B, c_in, H, W) -> out: (B, c_out, H//2, W//2)
        x = self.relu(x)
        out_1 = self.conv_1(x)
        out_2 = self.conv_2(x[:, :, 1:, 1:])
        out = torch.cat([out_1, out_2], dim=1)
        return self.bn(out)


class ENASMicroCell(nn.Module):
    """Local B-node DAG cell taking 2 previous cell outputs (h1, h2) (Section 2.4 & Figure 5)."""

    def __init__(self, num_nodes, c_prev_prev, c_prev, channels, is_reduction=False, prev_was_reduction=False):
        super().__init__()
        self.num_nodes = num_nodes
        self.channels = channels
        self.is_reduction = is_reduction

        # Align h1 spatially if the previous cell downsampled h2 via a Reduction Cell
        if prev_was_reduction:
            self.preprocess_1 = FactorizedReduce(c_prev_prev, channels)
        else:
            self.preprocess_1 = nn.Sequential(
                nn.ReLU(),
                nn.Conv2d(c_prev_prev, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
            )

        self.preprocess_2 = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(c_prev, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

        # Shared 5 operations per internal node m = 3..B
        self.node_ops_s1 = nn.ModuleList([
            self._make_op_dict(channels, stride=1) for _ in range(num_nodes - 2)
        ])
        self.node_ops_s2 = (
            nn.ModuleList([self._make_op_dict(channels, stride=2) for _ in range(num_nodes - 2)])
            if is_reduction
            else nn.ModuleList()
        )

        # 1x1 projection over loose ends (equivalent to channel concat + 1x1 Conv -> BN)
        self.out_projs = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
            for _ in range(num_nodes - 2)
        ])
        self.out_bn = nn.BatchNorm2d(channels)

    def _make_op_dict(self, channels, stride):
        return nn.ModuleDict({
            "identity": nn.Identity() if stride == 1 else FactorizedReduce(channels, channels),
            "sep_conv_3x3": DoubleSepConv(channels, kernel_size=3, stride=stride),
            "sep_conv_5x5": DoubleSepConv(channels, kernel_size=5, stride=stride),
            "avg_pool_3x3": nn.AvgPool2d(kernel_size=3, stride=stride, padding=1),
            "max_pool_3x3": nn.MaxPool2d(kernel_size=3, stride=stride, padding=1),
        })

    def _apply_op(self, slot, src_idx, op_name, x):
        # Reduction Cell: stride=2 only for input nodes 1 and 2; stride=1 for internal nodes >= 3
        if self.is_reduction and src_idx in (1, 2):
            return self.node_ops_s2[slot][op_name](x)
        return self.node_ops_s1[slot][op_name](x)

    def forward(self, h1_raw, h2_raw, cell_arch):
        """
        Args:
            h1_raw:    (B, c_prev_prev, H_prev_prev, W_prev_prev)
            h2_raw:    (B, c_prev, H, W)
            cell_arch: list of (num_nodes - 2) tuples (idx_A, op_A, idx_B, op_B)
        Returns:
            out:       (B, channels, H', W')
        """
        node_outputs = {
            1: self.preprocess_1(h1_raw),  # (B, channels, H, W)
            2: self.preprocess_2(h2_raw),  # (B, channels, H, W)
        }
        used_as_input = set()

        for slot, (idx_A, op_A, idx_B, op_B) in enumerate(cell_arch):
            node_id = slot + 3
            used_as_input.add(idx_A)
            used_as_input.add(idx_B)

            out_A = self._apply_op(slot, idx_A, op_A, node_outputs[idx_A])
            out_B = self._apply_op(slot, idx_B, op_B, node_outputs[idx_B])
            node_outputs[node_id] = out_A + out_B  # (B, channels, H', W')

        loose_slots = [
            node_id - 3
            for node_id in range(3, self.num_nodes + 1)
            if node_id not in used_as_input
        ]
        combined = sum(self.out_projs[s](node_outputs[s + 3]) for s in loose_slots)
        return self.out_bn(combined)


class ENASMicroNetwork(nn.Module):
    """3-block Micro ENAS CNN stacking N Normal Cells + 1 Reduction Cell per block (Figure 4)."""

    def __init__(
        self,
        num_classes=10,
        init_channels=16,
        num_normal_per_block=2,
        num_nodes=4,
        in_channels=3,
        num_blocks=3,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(init_channels),
        )

        self.cells = nn.ModuleList()
        c_prev_prev = init_channels
        c_prev = init_channels
        channels = init_channels
        prev_was_reduction = False

        for _ in range(num_blocks):
            for _ in range(num_normal_per_block):
                self.cells.append(
                    ENASMicroCell(
                        num_nodes=num_nodes,
                        c_prev_prev=c_prev_prev,
                        c_prev=c_prev,
                        channels=channels,
                        is_reduction=False,
                        prev_was_reduction=prev_was_reduction,
                    )
                )
                c_prev_prev, c_prev = c_prev, channels
                prev_was_reduction = False

            channels = channels * 2
            self.cells.append(
                ENASMicroCell(
                    num_nodes=num_nodes,
                    c_prev_prev=c_prev_prev,
                    c_prev=c_prev,
                    channels=channels,
                    is_reduction=True,
                    prev_was_reduction=prev_was_reduction,
                )
            )
            c_prev_prev, c_prev = c_prev, channels
            prev_was_reduction = True

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)
        self._he_init()

    def _he_init(self):
        # He initialization (Section 3.2)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x, micro_arch):
        """
        Args:
            x:          (B, in_channels, H, W)
            micro_arch: tuple (normal_cell_arch, reduction_cell_arch)
        Returns:
            logits:     (B, num_classes)
        """
        normal_arch, reduction_arch = micro_arch
        h1 = self.stem(x)
        h2 = h1

        for cell in self.cells:
            cell_arch = reduction_arch if cell.is_reduction else normal_arch
            h_new = cell(h1, h2, cell_arch)
            h1, h2 = h2, h_new

        pooled = self.global_pool(h2).flatten(1)  # (B, channels)
        logits = self.classifier(pooled)          # (B, num_classes)
        return logits
