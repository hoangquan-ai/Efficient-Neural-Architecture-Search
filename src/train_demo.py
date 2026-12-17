"""
End-to-End ENAS Demo (CPU-friendly):
1. Runs ENAS 2-phase search on a tiny RNN sequence prediction task AND a tiny Micro CNN image task.
2. Derives the best architecture on 1 validation minibatch (Section 2.2).
3. Re-trains the derived architecture from scratch (without search BatchNorm for RNN, Appendix A).
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cnn_micro import ENASMicroNetwork
from controller import ENASMicroController, ENASRNNController
from rnn_cell import ENASLanguageModel
from trainer import ControllerTrainer, ENASSearcher


def make_synthetic_lm_data(num_samples=256, seq_len=12, vocab_size=16):
    """Repeating pattern sequence task so a tiny RNN can learn quickly on CPU."""
    x_list, y_list = [], []
    for _ in range(num_samples):
        start = torch.randint(0, vocab_size, (1,)).item()
        step = torch.randint(1, 4, (1,)).item()
        seq = [(start + i * step) % vocab_size for i in range(seq_len + 1)]
        x_list.append(seq[:-1])
        y_list.append(seq[1:])
    return torch.tensor(x_list, dtype=torch.long), torch.tensor(y_list, dtype=torch.long)


def make_synthetic_image_data(num_samples=160, img_size=16, num_classes=4):
    """4-class synthetic spatial pattern dataset (horizontal/vertical/diagonal/checker) for CPU demo."""
    images = torch.randn(num_samples, 3, img_size, img_size) * 0.4
    labels = torch.randint(0, num_classes, (num_samples,))
    for i in range(num_samples):
        cls = labels[i].item()
        if cls == 0:
            images[i, 0, ::2, :] += 1.5   # horizontal stripes on channel 0
        elif cls == 1:
            images[i, 1, :, ::2] += 1.5   # vertical stripes on channel 1
        elif cls == 2:
            images[i, 2, : img_size // 2, : img_size // 2] += 1.5  # top-left block
        else:
            images[i, :, img_size // 2 :, img_size // 2 :] += 1.2  # bottom-right block
    return images, labels


def run_rnn_enas_demo():
    print("=" * 60)
    print("DEMO 1: ENAS RNN Cell Search + Derive + Re-train from Scratch")
    print("=" * 60)
    torch.manual_seed(42)

    vocab_size = 16
    x_train, y_train = make_synthetic_lm_data(256, seq_len=10, vocab_size=vocab_size)
    x_val, y_val = make_synthetic_lm_data(64, seq_len=10, vocab_size=vocab_size)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=32, shuffle=True)

    shared_model = ENASLanguageModel(vocab_size=vocab_size, hidden_size=32, num_nodes=4, use_batch_norm=True)
    controller = ENASRNNController(num_nodes=4, lstm_size=64, temperature=5.0, tanh_const=2.5)

    omega_opt = torch.optim.SGD(shared_model.parameters(), lr=2.0, weight_decay=1e-7)
    ctrl_trainer = ControllerTrainer(controller, lr=0.00035, baseline_decay=0.9, entropy_weight=0.0001)
    searcher = ENASSearcher(shared_model, controller, omega_opt, ctrl_trainer, grad_clip=0.25)

    def lm_loss_fn(logits, targets):
        return nn.functional.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))

    def lm_reward_fn(logits, targets):
        # Paper Section 2.2: reward = c / valid_ppl
        val_loss = lm_loss_fn(logits, targets).item()
        val_ppl = math.exp(min(val_loss, 20.0))
        return 80.0 / val_ppl

    for epoch in range(1, 6):
        train_loss = searcher.train_omega_epoch(train_loader, lm_loss_fn)
        avg_reward = searcher.train_theta_steps(val_loader, lm_reward_fn, num_steps=10)
        print(f"  [Search Epoch {epoch}/5] train_loss = {train_loss:.4f} | val_reward (80/ppl) = {avg_reward:.2f}")

    best_arch, best_reward = searcher.derive_architecture(val_loader, lm_reward_fn, num_samples=8)
    print(f"  Derived RNN Cell: {best_arch} (val_reward = {best_reward:.2f})")

    # Re-train derived cell from scratch without search BatchNorm (Appendix A: init [-0.04, 0.04])
    fixed_model = ENASLanguageModel(
        vocab_size=vocab_size, hidden_size=32, num_nodes=4, use_batch_norm=False, init_range=0.04
    )
    opt_fixed = torch.optim.Adam(fixed_model.parameters(), lr=0.02)
    for epoch in range(1, 6):
        fixed_model.train()
        for xb, yb in train_loader:
            loss = lm_loss_fn(fixed_model(xb, best_arch), yb)
            opt_fixed.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(fixed_model.parameters(), 0.25)
            opt_fixed.step()

    fixed_model.eval()
    with torch.no_grad():
        val_ppl = math.exp(lm_loss_fn(fixed_model(x_val, best_arch), y_val).item())
    print(f"  Re-trained Derived RNN val PPL = {val_ppl:.2f}\n")


def run_micro_cnn_enas_demo():
    print("=" * 60)
    print("DEMO 2: ENAS Micro CNN Search + Derive + Re-train from Scratch")
    print("=" * 60)
    torch.manual_seed(42)

    x_train, y_train = make_synthetic_image_data(128, img_size=16, num_classes=4)
    x_val, y_val = make_synthetic_image_data(64, img_size=16, num_classes=4)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=32, shuffle=True)

    shared_cnn = ENASMicroNetwork(
        num_classes=4, init_channels=8, num_normal_per_block=1, num_nodes=4, num_blocks=2
    )
    controller = ENASMicroController(num_nodes=4, lstm_size=64, temperature=5.0, tanh_const=2.5)

    omega_opt = torch.optim.SGD(shared_cnn.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(omega_opt, T_0=10, T_mult=2, eta_min=0.001)
    ctrl_trainer = ControllerTrainer(controller, lr=0.00035, baseline_decay=0.9, entropy_weight=0.1)
    searcher = ENASSearcher(shared_cnn, controller, omega_opt, ctrl_trainer, grad_clip=None)

    def acc_reward_fn(logits, targets):
        # Paper Section 2.2: reward = validation minibatch accuracy
        preds = logits.argmax(dim=1)
        return (preds == targets).float().mean().item()

    for epoch in range(1, 5):
        train_loss = searcher.train_omega_epoch(train_loader, nn.functional.cross_entropy)
        scheduler.step()
        avg_acc = searcher.train_theta_steps(val_loader, acc_reward_fn, num_steps=8)
        print(f"  [Search Epoch {epoch}/4] train_loss = {train_loss:.4f} | val_acc = {avg_acc * 100:.1f}%")

    best_arch, best_acc = searcher.derive_architecture(val_loader, acc_reward_fn, num_samples=6)
    print(f"  Derived Normal Cell:    {best_arch[0]}")
    print(f"  Derived Reduction Cell: {best_arch[1]}")
    print(f"  Derived val_acc (shared weights) = {best_acc * 100:.1f}%")


if __name__ == "__main__":
    run_rnn_enas_demo()
    run_micro_cnn_enas_demo()
