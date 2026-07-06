"""Automatic differentiation helpers.

A PINN's key trick: instead of approximating derivatives on a grid (like finite
differences), we get them *exactly* from the network using autograd. ``derivative``
computes d(output)/d(input); call it twice for a second derivative.
"""

from __future__ import annotations

import torch


def derivative(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """First derivative d(outputs)/d(inputs), same shape as ``inputs``.

    ``create_graph=True`` keeps the computation differentiable, so we can take
    further derivatives (e.g. u_xx) and backprop through the residual during training.
    """
    grad = torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]
    return grad
