"""
Autoregressive LSTM Controllers for ENAS (RNN Cell, Macro CNN, and Micro CNN).

Paper references:
- Section 2.2 (100-unit LSTM controller, autoregressive sampling)
- Section 3.1 & 3.2 (temperature=5.0, tanh_const=2.5, uniform [-0.1, 0.1] init, KL sparsity)
- Section 2.3 & Figure 3 (Macro CNN controller)
- Section 2.4 & Figure 5 (Micro CNN controller: 2(B - 2) decision blocks)
"""

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical

from cnn_macro import MACRO_OPS
from cnn_micro import MICRO_OPS
from rnn_cell import RNN_ACTIVATIONS


class _BaseENASController(nn.Module):
    """Shared logit-shaping and uniform [-0.1, 0.1] initialization utilities."""

    def __init__(self, lstm_size=100, temperature=5.0, tanh_const=2.5):
        super().__init__()
        self.lstm_size = lstm_size
        self.temperature = temperature
        self.tanh_const = tanh_const
        self.g_emb = nn.Parameter(torch.zeros(1, lstm_size))
        self.lstm = nn.LSTMCell(lstm_size, lstm_size)

    def _init_parameters(self):
        # Uniform initialization in [-0.1, 0.1] (Section 3.2 & Appendix A)
        for param in self.parameters():
            nn.init.uniform_(param, -0.1, 0.1)

    def _shape_logits(self, raw_logits):
        return self.tanh_const * torch.tanh(raw_logits / self.temperature)

    def _sample_categorical(self, raw_logits):
        shaped = self._shape_logits(raw_logits)
        dist = Categorical(logits=shaped)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy()


class ENASRNNController(_BaseENASController):
    """Autoregressive LSTM controller for N-node ENAS RNN Cells (Figure 1 Right)."""

    def __init__(self, num_nodes=4, lstm_size=100, temperature=5.0, tanh_const=2.5):
        super().__init__(lstm_size=lstm_size, temperature=temperature, tanh_const=tanh_const)
        self.num_nodes = num_nodes

        self.act_emb = nn.Embedding(len(RNN_ACTIVATIONS), lstm_size)
        self.W_act = nn.Linear(lstm_size, len(RNN_ACTIVATIONS), bias=False)

        # Anchor attention for variable-length previous node selection
        self.W_prev = nn.Linear(lstm_size, lstm_size, bias=False)
        self.W_curr = nn.Linear(lstm_size, lstm_size, bias=False)
        self.v_attn = nn.Linear(lstm_size, 1, bias=False)

        self._init_parameters()

    def forward(self):
        device = self.g_emb.device
        h = torch.zeros(1, self.lstm_size, device=device)
        c = torch.zeros(1, self.lstm_size, device=device)

        arch = []
        anchors = []
        total_log_prob = torch.tensor(0.0, device=device)
        total_entropy = torch.tensor(0.0, device=device)

        # Node 1: pick activation f_1 from empty embedding
        h, c = self.lstm(self.g_emb, (h, c))
        act_idx, lp, ent = self._sample_categorical(self.W_act(h).squeeze(0))
        arch.append((None, RNN_ACTIVATIONS[act_idx.item()]))
        anchors.append(h)
        total_log_prob = total_log_prob + lp
        total_entropy = total_entropy + ent
        inputs = self.act_emb(act_idx).unsqueeze(0)

        # Nodes 2..N: pick (prev_idx, activation)
        for _ in range(2, self.num_nodes + 1):
            h, c = self.lstm(inputs, (h, c))
            anchor_matrix = torch.cat(anchors, dim=0)  # (dst - 1, lstm_size)
            prev_logits = self.v_attn(
                torch.tanh(self.W_prev(anchor_matrix) + self.W_curr(h))
            ).squeeze(-1)                              # (dst - 1,)

            prev_zero_idx, lp1, ent1 = self._sample_categorical(prev_logits)
            total_log_prob = total_log_prob + lp1
            total_entropy = total_entropy + ent1

            inputs = anchors[prev_zero_idx.item()]
            h, c = self.lstm(inputs, (h, c))
            act_idx, lp2, ent2 = self._sample_categorical(self.W_act(h).squeeze(0))
            total_log_prob = total_log_prob + lp2
            total_entropy = total_entropy + ent2

            arch.append((prev_zero_idx.item() + 1, RNN_ACTIVATIONS[act_idx.item()]))
            anchors.append(h)
            inputs = self.act_emb(act_idx).unsqueeze(0)

        return arch, total_log_prob, total_entropy


class ENASMacroController(_BaseENASController):
    """Autoregressive LSTM controller for Macro CNNs with skip-connection KL sparsity (rho=0.4)."""

    def __init__(self, num_layers=6, lstm_size=100, temperature=5.0, tanh_const=2.5, skip_target=0.4):
        super().__init__(lstm_size=lstm_size, temperature=temperature, tanh_const=tanh_const)
        self.num_layers = num_layers
        self.skip_target = skip_target

        self.op_emb = nn.Embedding(len(MACRO_OPS), lstm_size)
        self.W_op = nn.Linear(lstm_size, len(MACRO_OPS), bias=False)

        # Anchor attention for binary skip connections
        self.W_prev = nn.Linear(lstm_size, lstm_size, bias=False)
        self.W_curr = nn.Linear(lstm_size, lstm_size, bias=False)
        self.v_skip = nn.Linear(lstm_size, 1, bias=False)

        self._init_parameters()

    def forward(self):
        device = self.g_emb.device
        h = torch.zeros(1, self.lstm_size, device=device)
        c = torch.zeros(1, self.lstm_size, device=device)

        macro_arch = []
        anchors = []
        total_log_prob = torch.tensor(0.0, device=device)
        total_entropy = torch.tensor(0.0, device=device)
        total_kl = torch.tensor(0.0, device=device)
        rho = self.skip_target

        inputs = self.g_emb
        for layer_idx in range(1, self.num_layers + 1):
            # 1. Sample operation among 6 MACRO_OPS
            h, c = self.lstm(inputs, (h, c))
            op_idx, lp_op, ent_op = self._sample_categorical(self.W_op(h).squeeze(0))
            total_log_prob = total_log_prob + lp_op
            total_entropy = total_entropy + ent_op
            inputs = self.op_emb(op_idx).unsqueeze(0)

            # 2. Sample binary skip connections from previous layers 1..(layer_idx - 1)
            skip_flags = []
            if layer_idx > 1:
                h, c = self.lstm(inputs, (h, c))
                anchor_matrix = torch.cat(anchors, dim=0)  # (layer_idx - 1, lstm_size)
                skip_logits = self._shape_logits(
                    self.v_skip(torch.tanh(self.W_prev(anchor_matrix) + self.W_curr(h))).squeeze(-1)
                )
                skip_dist = Bernoulli(logits=skip_logits)
                skip_samples = skip_dist.sample()          # (layer_idx - 1,)

                total_log_prob = total_log_prob + skip_dist.log_prob(skip_samples).sum()
                total_entropy = total_entropy + skip_dist.entropy().sum()

                # KL divergence D_KL(p || rho) for skip sparsity (Section 3.2)
                probs = skip_dist.probs.clamp(1e-6, 1.0 - 1e-6)
                kl = probs * torch.log(probs / rho) + (1.0 - probs) * torch.log((1.0 - probs) / (1.0 - rho))
                total_kl = total_kl + kl.sum()

                skip_flags = [int(v) for v in skip_samples.tolist()]

                # Feed average of selected skip anchors (or empty embedding) to next step
                selected = [anchors[j] for j, flag in enumerate(skip_flags) if flag == 1]
                inputs = torch.stack(selected, dim=0).mean(dim=0) if selected else self.g_emb

            anchors.append(h)
            macro_arch.append((MACRO_OPS[op_idx.item()], skip_flags))

        return macro_arch, total_log_prob, total_entropy, total_kl


class ENASMicroController(_BaseENASController):
    """Autoregressive LSTM controller sampling Normal Cell then conditioned Reduction Cell."""

    def __init__(self, num_nodes=4, lstm_size=100, temperature=5.0, tanh_const=2.5):
        super().__init__(lstm_size=lstm_size, temperature=temperature, tanh_const=tanh_const)
        self.num_nodes = num_nodes

        self.op_emb = nn.Embedding(len(MICRO_OPS), lstm_size)
        self.W_op = nn.Linear(lstm_size, len(MICRO_OPS), bias=False)

        self.W_prev = nn.Linear(lstm_size, lstm_size, bias=False)
        self.W_curr = nn.Linear(lstm_size, lstm_size, bias=False)
        self.v_attn = nn.Linear(lstm_size, 1, bias=False)

        self._init_parameters()

    def _sample_single_cell(self, h, c, inputs):
        cell_arch = []
        anchors = []
        total_lp = torch.tensor(0.0, device=h.device)
        total_ent = torch.tensor(0.0, device=h.device)

        # Create initial anchor hidden states for the 2 fixed input nodes (Node 1 and Node 2)
        for _ in range(2):
            h, c = self.lstm(inputs, (h, c))
            anchors.append(h)
            inputs = self.g_emb

        # Sample (idx_A, idx_B, op_A, op_B) for each internal node 3..B (Figure 5 Top)
        for _ in range(3, self.num_nodes + 1):
            anchor_matrix = torch.cat(anchors, dim=0)

            # index A
            h, c = self.lstm(inputs, (h, c))
            logits_A = self.v_attn(torch.tanh(self.W_prev(anchor_matrix) + self.W_curr(h))).squeeze(-1)
            idx_A, lp_A, ent_A = self._sample_categorical(logits_A)
            inputs = anchors[idx_A.item()]

            # index B
            h, c = self.lstm(inputs, (h, c))
            logits_B = self.v_attn(torch.tanh(self.W_prev(anchor_matrix) + self.W_curr(h))).squeeze(-1)
            idx_B, lp_B, ent_B = self._sample_categorical(logits_B)
            inputs = anchors[idx_B.item()]

            # op A
            h, c = self.lstm(inputs, (h, c))
            op_A, lp_opA, ent_opA = self._sample_categorical(self.W_op(h).squeeze(0))
            inputs = self.op_emb(op_A).unsqueeze(0)

            # op B
            h, c = self.lstm(inputs, (h, c))
            op_B, lp_opB, ent_opB = self._sample_categorical(self.W_op(h).squeeze(0))
            inputs = self.op_emb(op_B).unsqueeze(0)

            anchors.append(h)
            total_lp = total_lp + lp_A + lp_B + lp_opA + lp_opB
            total_ent = total_ent + ent_A + ent_B + ent_opA + ent_opB
            cell_arch.append((
                idx_A.item() + 1,
                MICRO_OPS[op_A.item()],
                idx_B.item() + 1,
                MICRO_OPS[op_B.item()],
            ))

        return cell_arch, total_lp, total_ent, h, c, inputs

    def forward(self):
        # Sample Normal Cell, then sample Reduction Cell conditioned on LSTM state (Section 2.4)
        device = self.g_emb.device
        h = torch.zeros(1, self.lstm_size, device=device)
        c = torch.zeros(1, self.lstm_size, device=device)
        inputs = self.g_emb

        normal_arch, lp_n, ent_n, h, c, inputs = self._sample_single_cell(h, c, inputs)
        reduction_arch, lp_r, ent_r, _, _, _ = self._sample_single_cell(h, c, inputs)

        return (normal_arch, reduction_arch), (lp_n + lp_r), (ent_n + ent_r)
