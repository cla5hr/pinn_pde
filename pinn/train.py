"""Generic PINN trainer.

The loss has three parts, all mean-squared:
* residual - how badly the network violates the PDE inside the domain,
* initial  - mismatch with the initial condition u(x, 0),
* boundary - mismatch with the boundary conditions.

Minimising their weighted sum forces the network to obey the physics. No labelled
solution data is used for training.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch

from pinn.config import TrainConfig
from pinn.model import MLP
from pinn.problems import Problem


@dataclass
class TrainResult:
    model: MLP
    history: List[Dict] = field(default_factory=list)

    @property
    def final_loss(self) -> float:
        return self.history[-1]["loss"] if self.history else float("nan")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(problem: Problem, cfg: TrainConfig, device: str = "cpu", verbose: bool = True) -> TrainResult:
    set_seed(cfg.seed)
    model = MLP(in_dim=2, out_dim=1, hidden_layers=cfg.hidden_layers, activation=cfg.activation).to(device)

    # Fixed collocation points (sampled once for reproducibility and speed).
    xi, ti = problem.sample_interior(cfg.n_interior, device)
    x0, t0, u0 = problem.sample_initial(cfg.n_initial, device)
    xb, tb, ub = problem.sample_boundary(cfg.n_boundary, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    mse = torch.nn.MSELoss()
    history: List[Dict] = []

    for it in range(1, cfg.iterations + 1):
        optimizer.zero_grad()

        res = problem.residual(model, xi, ti)
        loss_r = mse(res, torch.zeros_like(res))
        loss_i = mse(model(x0, t0), u0)
        loss_b = mse(model(xb, tb), ub)
        loss = cfg.w_residual * loss_r + cfg.w_initial * loss_i + cfg.w_boundary * loss_b

        loss.backward()
        optimizer.step()

        if it % cfg.log_every == 0 or it == 1 or it == cfg.iterations:
            entry = {
                "iter": it,
                "loss": float(loss.item()),
                "loss_residual": float(loss_r.item()),
                "loss_initial": float(loss_i.item()),
                "loss_boundary": float(loss_b.item()),
            }
            history.append(entry)
            if verbose:
                print(
                    f"iter {it:>6} | loss {entry['loss']:.3e} "
                    f"(pde {entry['loss_residual']:.2e}, ic {entry['loss_initial']:.2e}, "
                    f"bc {entry['loss_boundary']:.2e})"
                )

    return TrainResult(model=model, history=history)
