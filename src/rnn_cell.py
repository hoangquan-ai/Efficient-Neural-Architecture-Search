"""
ENAS Recurrent Cell & Language Model with Parameter Sharing and Highway Connections.

Paper references:
- Section 2.1 (Designing Recurrent Cells) & Figure 1
- Section 3.1 (Highway Connections, Weight Tying)
- Appendix A (Equations 2-5, Uniform Initialization, BatchNorm stabilization)
"""

import torch
import torch.nn as nn

RNN_ACTIVATIONS = ["tanh", "relu", "identity", "sigmoid"]


class ENASRNNCell(nn.Module):
    """DAG-based recurrent cell where all child architectures share edge matrices omega."""

    def __init__(self, input_size, hidden_size, num_nodes=4, use_batch_norm=True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_nodes = num_nodes
        self.use_batch_norm = use_batch_norm

        # Shared matrices for Node 1 (Appendix A, Eq. 2 & 3)
        self.W_xc = nn.Linear(input_size, hidden_size, bias=False)
        self.W_0c = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_xh = nn.Linear(input_size, hidden_size, bias=False)
        self.W_1h = nn.Linear(hidden_size, hidden_size, bias=False)

        # Shared matrices for every directed edge (src -> dst) with src < dst (Eq. 4 & 5)
        self.W_c = nn.ModuleDict()
        self.W_h = nn.ModuleDict()
        for dst in range(2, num_nodes + 1):
            for src in range(1, dst):
                edge_key = f"{src}_to_{dst}"
                self.W_c[edge_key] = nn.Linear(hidden_size, hidden_size, bias=False)
                self.W_h[edge_key] = nn.Linear(hidden_size, hidden_size, bias=False)

        # Optional BatchNorm after averaging loose ends during search (Appendix A)
        if use_batch_norm:
            self.bn = nn.BatchNorm1d(hidden_size)

    def _apply_activation(self, tensor, act_name):
        if act_name == "tanh":
            return torch.tanh(tensor)
        if act_name == "relu":
            return torch.relu(tensor)
        if act_name == "identity":
            return tensor
        if act_name == "sigmoid":
            return torch.sigmoid(tensor)
        raise ValueError(f"Unknown activation: {act_name}")

    def forward(self, x_t, h_prev, arch):
        """
        Args:
            x_t:    (batch_size, input_size)
            h_prev: (batch_size, hidden_size)
            arch:   list of N tuples [(None, act_1), (prev_2, act_2), ..., (prev_N, act_N)]
        Returns:
            h_t:    (batch_size, hidden_size)
        """
        node_outputs = {}
        used_as_input = set()

        # Node 1 (Eq. 2 & 3)
        _, act_1 = arch[0]
        c1 = torch.sigmoid(self.W_xc(x_t) + self.W_0c(h_prev))
        u1 = self._apply_activation(self.W_xh(x_t) + self.W_1h(h_prev), act_1)
        node_outputs[1] = c1 * u1 + (1.0 - c1) * h_prev  # (batch_size, hidden_size)

        # Nodes 2..N (Eq. 4 & 5)
        for dst in range(2, self.num_nodes + 1):
            prev_idx, act_name = arch[dst - 1]
            used_as_input.add(prev_idx)

            h_in = node_outputs[prev_idx]  # (batch_size, hidden_size)
            edge_key = f"{prev_idx}_to_{dst}"
            c_l = torch.sigmoid(self.W_c[edge_key](h_in))
            u_l = self._apply_activation(self.W_h[edge_key](h_in), act_name)
            node_outputs[dst] = c_l * u_l + (1.0 - c_l) * h_in

        # Average all loose ends (nodes never used as inputs to later nodes)
        loose_ends = [
            node_outputs[node_id]
            for node_id in range(1, self.num_nodes + 1)
            if node_id not in used_as_input
        ]
        h_t = torch.stack(loose_ends, dim=0).mean(dim=0)  # (batch_size, hidden_size)

        if self.use_batch_norm:
            h_t = self.bn(h_t)

        return h_t


class ENASLanguageModel(nn.Module):
    """Sequence model wrapping ENASRNNCell with Weight Tying (Section 3.1) and Appendix A init."""

    def __init__(
        self,
        vocab_size,
        hidden_size=64,
        num_nodes=4,
        use_batch_norm=True,
        tie_weights=True,
        init_range=0.025,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.rnn_cell = ENASRNNCell(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_nodes=num_nodes,
            use_batch_norm=use_batch_norm,
        )
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=False)

        # Tie word embedding and softmax weights (Section 3.1, Inan et al., 2017)
        if tie_weights:
            self.decoder.weight = self.embedding.weight

        self._init_weights(init_range)

    def _init_weights(self, init_range):
        # Uniform in [-0.025, 0.025] during search, [-0.04, 0.04] when re-training (Appendix A)
        for name, param in self.named_parameters():
            if "bn" not in name:
                nn.init.uniform_(param, -init_range, init_range)

    def forward(self, token_ids, arch):
        """
        Args:
            token_ids: (batch_size, seq_len)
            arch:      list of N tuples from ENASRNNController
        Returns:
            logits:    (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = token_ids.shape
        device = token_ids.device

        embedded = self.embedding(token_ids)  # (batch_size, seq_len, hidden_size)
        h = torch.zeros(batch_size, self.hidden_size, device=device)

        outputs = []
        for t in range(seq_len):
            x_t = embedded[:, t, :]           # (batch_size, hidden_size)
            h = self.rnn_cell(x_t, h, arch)   # (batch_size, hidden_size)
            outputs.append(h)

        stacked_h = torch.stack(outputs, dim=1)  # (batch_size, seq_len, hidden_size)
        logits = self.decoder(stacked_h)         # (batch_size, seq_len, vocab_size)
        return logits
