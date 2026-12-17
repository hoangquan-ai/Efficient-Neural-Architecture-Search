"""
ENAS Alternating 2-Phase Trainer (REINFORCE + EMA Baseline + Monte Carlo M=1) and Derivation.

Paper references:
- Section 2.2 (Training omega with M=1 Eq. 1, Training theta with REINFORCE + EMA baseline, Deriving Architectures)
- Section 3.1 & 3.2 (Adam lr=0.00035, entropy bonus, optional KL sparsity penalty)
"""

import torch
import torch.nn as nn


class ControllerTrainer:
    """Optimizes controller parameters theta via REINFORCE with an EMA baseline."""

    def __init__(
        self,
        controller,
        lr=0.00035,
        baseline_decay=0.95,
        entropy_weight=0.0001,
        kl_weight=0.0,
    ):
        self.controller = controller
        self.optimizer = torch.optim.Adam(controller.parameters(), lr=lr)
        self.baseline_decay = baseline_decay
        self.entropy_weight = entropy_weight
        self.kl_weight = kl_weight
        self.baseline = None

    def step(self, raw_reward, total_log_prob, total_entropy, kl_divergence=None):
        """Perform one REINFORCE gradient update on controller parameters theta."""
        shaped_reward = raw_reward + self.entropy_weight * total_entropy.detach().item()
        if kl_divergence is not None and self.kl_weight > 0.0:
            shaped_reward = shaped_reward - self.kl_weight * kl_divergence.detach().item()

        # Compute advantage using previous baseline (unbiased), then update EMA baseline
        if self.baseline is None:
            self.baseline = shaped_reward
            advantage = 0.0
        else:
            advantage = shaped_reward - self.baseline
            self.baseline = (
                self.baseline_decay * self.baseline
                + (1.0 - self.baseline_decay) * shaped_reward
            )

        loss = -advantage * total_log_prob
        if kl_divergence is not None and self.kl_weight > 0.0:
            loss = loss + self.kl_weight * kl_divergence

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item(), advantage, self.baseline


class ENASSearcher:
    """Runs ENAS alternating Phase 1 (train omega) and Phase 2 (train theta), then derives best arch."""

    def __init__(self, shared_model, controller, omega_optimizer, ctrl_trainer, grad_clip=0.25):
        self.shared_model = shared_model
        self.controller = controller
        self.omega_optimizer = omega_optimizer
        self.ctrl_trainer = ctrl_trainer
        self.grad_clip = grad_clip

    def _unpack_controller_output(self, ctrl_out):
        if len(ctrl_out) == 4:
            return ctrl_out  # (arch, log_prob, entropy, kl_div) for Macro CNN
        arch, log_prob, entropy = ctrl_out
        return arch, log_prob, entropy, None

    def train_omega_epoch(self, train_loader, loss_fn):
        """Phase 1: Freeze theta, update shared parameters omega for 1 epoch with M = 1 (Eq. 1)."""
        self.shared_model.train()
        self.controller.eval()
        total_loss = 0.0

        for x_batch, y_batch in train_loader:
            with torch.no_grad():
                arch, _, _, _ = self._unpack_controller_output(self.controller())

            logits = self.shared_model(x_batch, arch)
            loss = loss_fn(logits, y_batch)

            self.omega_optimizer.zero_grad()
            loss.backward()
            if self.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.shared_model.parameters(), self.grad_clip)
            self.omega_optimizer.step()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    def train_theta_steps(self, val_loader, reward_fn, num_steps=50):
        """Phase 2: Freeze omega, update controller theta via REINFORCE on validation minibatches."""
        self.controller.train()
        self.shared_model.train()  # fresh batch statistics for BatchNorm across shifting subgraphs
        val_iter = iter(val_loader)
        total_reward = 0.0

        for _ in range(num_steps):
            try:
                x_val, y_val = next(val_iter)
            except StopIteration:
                val_iter = iter(val_loader)
                x_val, y_val = next(val_iter)

            arch, log_prob, entropy, kl_div = self._unpack_controller_output(self.controller())

            with torch.no_grad():
                logits = self.shared_model(x_val, arch)
                reward = reward_fn(logits, y_val)

            self.ctrl_trainer.step(reward, log_prob, entropy, kl_divergence=kl_div)
            total_reward += reward

        return total_reward / num_steps

    def derive_architecture(self, val_loader, reward_fn, num_samples=10):
        """Deriving Architectures (Section 2.2): sample K candidates, score on 1 val batch, pick max."""
        self.controller.eval()
        self.shared_model.train()
        x_val, y_val = next(iter(val_loader))

        best_arch = None
        best_reward = float("-inf")

        with torch.no_grad():
            for _ in range(num_samples):
                arch, _, _, _ = self._unpack_controller_output(self.controller())
                logits = self.shared_model(x_val, arch)
                reward = reward_fn(logits, y_val)
                if reward > best_reward:
                    best_reward = reward
                    best_arch = arch

        return best_arch, best_reward
