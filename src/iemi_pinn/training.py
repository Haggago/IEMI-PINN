import random
from pathlib import Path

import numpy as np
import torch
from torch import optim

from .losses import complex_pde_loss
from .model import CablePINN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_collocation(n, seed=2026):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 10)).astype(np.float32)
    x[:, 0] = rng.random(n)
    x[:, 1] = rng.uniform(300 / 1500, 1.0, n)
    x[:, 2] = rng.uniform(1.0, 2.0, n)
    x[:, 3] = rng.uniform(0.01, 0.03, n)
    x[:, 4] = rng.uniform(0, 1.0, n)
    x[:, 5] = rng.uniform(0, 1.0, n)
    x[:, 6] = rng.uniform(0, 1.0, n)
    x[:, 7] = rng.choice([10, 50, 180, 500], n)
    x[:, 7] /= 500.0
    x[:, 8] = rng.choice([10, 50, 180, 500], n)
    x[:, 8] /= 500.0
    x[:, 9] = rng.integers(0, 2, n)
    return torch.from_numpy(x)


def train_pinn(model, collocation, epochs=3000, lr=2e-3):
    set_seed(2026)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        pde = complex_pde_loss(model, collocation)

        s = collocation[:, 0:1]
        omega = collocation[:, 1:2]
        length = collocation[:, 2:3]
        zc = torch.clamp(179.0 - 20.0 * collocation[:, 9:10], 50.0, 250.0)
        beta = omega * length
        source = (1.0 - s) * torch.cos(beta) * 0.05
        y = model(collocation)
        target_vr = source
        target_vi = (1.0 - s) * torch.sin(beta) * 0.05
        target_ir = source / zc
        target_ii = target_vi / zc
        data = (
            (y[:, 0:1] - target_vr).square().mean()
            + (y[:, 1:2] - target_vi).square().mean()
            + (y[:, 2:3] - target_ir).square().mean()
            + (y[:, 3:4] - target_ii).square().mean()
        )
        loss = pde + 0.1 * data
        loss.backward()
        optimizer.step()
        scheduler.step()
        history.append({
            "epoch": epoch,
            "loss": float(loss.item()),
            "pde": float(pde.item()),
            "data": float(data.item()),
        })
    return history


def save_checkpoint(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
