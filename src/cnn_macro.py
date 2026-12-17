"""
ENAS Macro Search Space for Convolutional Networks.

Paper references:
- Section 2.3 (Designing Convolutional Networks) & Figure 3
- Section 3.2 (CIFAR-10 Macro Search Space, He Initialization)
- Appendix B (ReLU-Conv-BN ordering, Stabilizing Stochastic Skip Connections, Global Avg Pooling)
"""

import torch
import torch.nn as nn

MACRO_OPS = [
    "conv_3x3",
    "conv_5x5",
    "sep_conv_3x3",
    "sep_conv_5x5",
    "max_pool_3x3",
    "avg_pool_3x3",
]


class MacroENASLayer(nn.Module):
    """Single shared layer in the Macro ENAS search space (6 ops + stochastic skip connections)."""

    def __init__(self, layer_idx, channels):
        super().__init__()
        self.layer_idx = layer_idx
        self.channels = channels

        # 6 candidate operations following ReLU -> Conv -> BatchNorm (Section 2.3 & Appendix B)
        self.ops = nn.ModuleDict({
            "conv_3x3": nn.Sequential(
                nn.ReLU(),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
            ),
            "conv_5x5": nn.Sequential(
                nn.ReLU(),
                nn.Conv2d(channels, channels, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm2d(channels),
            ),
            "sep_conv_3x3": nn.Sequential(
                nn.ReLU(),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
            ),
            "sep_conv_5x5": nn.Sequential(
                nn.ReLU(),
                nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
            ),
            "max_pool_3x3": nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            "avg_pool_3x3": nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
        })

        # 1x1 Conv projection per skip source (mathematically identical to concat + 1x1 Conv)
        self.own_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.skip_projs = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
            for _ in range(layer_idx - 1)
        ])
        self.skip_bn = nn.BatchNorm2d(channels)
        self.skip_relu = nn.ReLU()

    def forward(self, prev_outputs, op_name, skip_flags):
        """
        Args:
            prev_outputs: list of tensors from earlier layers, each (B, C, H, W)
            op_name:      one of MACRO_OPS
            skip_flags:   list of length (layer_idx - 1) with values 0 or 1
        Returns:
            out:          (B, C, H, W)
        """
        x_in = prev_outputs[-1]
        out = self.ops[op_name](x_in)  # (B, C, H, W)

        # Stabilize stochastic skip connections via 1x1 Conv + BN + ReLU (Appendix B)
        if len(skip_flags) > 0 and any(flag == 1 for flag in skip_flags):
            combined = self.own_proj(out)
            for j, flag in enumerate(skip_flags):
                if flag == 1:
                    combined = combined + self.skip_projs[j](prev_outputs[j])
            out = self.skip_relu(self.skip_bn(combined))

        return out


class ENASMacroNetwork(nn.Module):
    """Full L-layer Macro ENAS CNN with fixed spatial pooling stages and Global Average Pooling."""

    def __init__(self, num_layers=6, channels=24, num_classes=10, in_channels=3):
        super().__init__()
        self.num_layers = num_layers
        self.channels = channels

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

        self.layers = nn.ModuleList([
            MacroENASLayer(layer_idx=k, channels=channels)
            for k in range(1, num_layers + 1)
        ])

        # Fixed pooling layers placed at 1/3 and 2/3 depth (matching Figure 7)
        self.pool_positions = {num_layers // 3, (2 * num_layers) // 3}
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Global Average Pooling + Softmax classifier (Appendix B)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)
        self._he_init()

    def _he_init(self):
        # He initialization (Section 3.2)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x, macro_arch):
        """
        Args:
            x:          (B, in_channels, H, W)
            macro_arch: list of L tuples (op_name, skip_flags)
        Returns:
            logits:     (B, num_classes)
        """
        stem_out = self.stem(x)  # (B, C, H, W)
        prev_outputs = []

        for idx, layer in enumerate(self.layers):
            op_name, skip_flags = macro_arch[idx]
            inputs_so_far = [stem_out] if idx == 0 else prev_outputs
            out = layer(inputs_so_far, op_name, skip_flags)
            prev_outputs.append(out)

            # Downsample all stored feature maps together when crossing a pooling stage
            layer_num = idx + 1
            if layer_num in self.pool_positions and layer_num < self.num_layers:
                prev_outputs = [self.pool(feat) for feat in prev_outputs]

        pooled = self.global_pool(prev_outputs[-1]).flatten(1)  # (B, C)
        logits = self.classifier(pooled)                        # (B, num_classes)
        return logits
