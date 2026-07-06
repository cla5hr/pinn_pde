"""The neural network that represents the PDE solution u(x, t)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

_ACTIVATIONS = {"tanh": nn.Tanh, "sin": None, "gelu": nn.GELU, "relu": nn.ReLU}


class MLP(nn.Module):
    """A simple fully-connected network: (x, t) -> u.

    ``tanh`` is the usual choice for PINNs because it is smooth and infinitely
    differentiable, which matters since we take 2nd derivatives of the output.
    """

    def __init__(self, in_dim: int = 2, out_dim: int = 1,
                 hidden_layers: List[int] | None = None, activation: str = "tanh"):
        super().__init__()
        hidden_layers = hidden_layers or [64, 64, 64, 64]
        act = _ACTIVATIONS.get(activation, nn.Tanh) or nn.Tanh

        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_layers:
            layers += [nn.Linear(prev, h), act()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, t], dim=1))
