from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class SurrogateMlp(nn.Module):
    def __init__(self, in_dim: int = 14, hidden_dim: int = 64, out_dim: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_surrogate_model(
    features: np.ndarray,
    targets: np.ndarray,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
    save_pt_path: Path | None = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)

    in_mean = x.mean(axis=0).astype(np.float32)
    in_std = np.maximum(x.std(axis=0), 1e-3).astype(np.float32)
    out_mean = y.mean(axis=0).astype(np.float32)
    out_std = np.maximum(y.std(axis=0), 1e-3).astype(np.float32)

    x_norm = np.clip((x - in_mean) / in_std, -10.0, 10.0)
    y_norm = (y - out_mean) / out_std

    ds = TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_norm))
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)

    model = SurrogateMlp(in_dim=x.shape[1], hidden_dim=64, out_dim=y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        count = 0
        for bx, by in loader:
            opt.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * len(bx)
            count += len(bx)
        final_loss = epoch_loss / max(1, count)

    model.eval()
    bundle = {
        "model": model,
        "state_dict": model.state_dict(),
        "in_mean": in_mean,
        "in_std": in_std,
        "out_mean": out_mean,
        "out_std": out_std,
        "train_mse": final_loss,
    }
    if save_pt_path is not None:
        save_pt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_pt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "state_dict": model.state_dict(),
                "in_mean": in_mean,
                "in_std": in_std,
                "out_mean": out_mean,
                "out_std": out_std,
                "train_mse": final_loss,
            },
            tmp,
        )
        tmp.replace(save_pt_path)
    return bundle
