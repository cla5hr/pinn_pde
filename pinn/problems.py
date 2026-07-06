"""PDE problem definitions: domain, initial/boundary conditions, and PDE residual.

Each problem knows how to sample collocation points and how to compute its PDE
residual from the network. The trainer is generic and works with any problem here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

from pinn.model import MLP
from pinn.pde import derivative


@dataclass
class Domain:
    x_min: float
    x_max: float
    t_min: float
    t_max: float


class Problem:
    name = "base"
    domain: Domain

    def sample_interior(self, n: int, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        x = _uniform(n, self.domain.x_min, self.domain.x_max, device).requires_grad_(True)
        t = _uniform(n, self.domain.t_min, self.domain.t_max, device).requires_grad_(True)
        return x, t

    def sample_initial(self, n, device="cpu"):
        raise NotImplementedError

    def sample_boundary(self, n, device="cpu"):
        raise NotImplementedError

    def residual(self, model: MLP, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def exact(self, x: np.ndarray, t: np.ndarray) -> Optional[np.ndarray]:
        return None


class HeatEquation(Problem):
    """u_t = alpha * u_xx on x in [0,1], t in [0,1].

    IC:  u(x,0) = sin(pi x)
    BC:  u(0,t) = u(1,t) = 0
    Exact: u(x,t) = exp(-alpha pi^2 t) sin(pi x)
    """

    name = "heat"

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.domain = Domain(0.0, 1.0, 0.0, 1.0)

    def sample_initial(self, n, device="cpu"):
        x = _uniform(n, 0.0, 1.0, device)
        t = torch.zeros_like(x)
        u0 = torch.sin(math.pi * x)
        return x, t, u0

    def sample_boundary(self, n, device="cpu"):
        t = _uniform(n, 0.0, 1.0, device)
        x0 = torch.zeros_like(t)
        x1 = torch.ones_like(t)
        x = torch.cat([x0, x1], dim=0)
        t = torch.cat([t, t], dim=0)
        u = torch.zeros_like(x)
        return x, t, u

    def residual(self, model, x, t):
        u = model(x, t)
        u_t = derivative(u, t)
        u_x = derivative(u, x)
        u_xx = derivative(u_x, x)
        return u_t - self.alpha * u_xx

    def exact(self, x, t):
        return np.exp(-self.alpha * math.pi**2 * t) * np.sin(math.pi * x)


class BurgersEquation(Problem):
    """u_t + u u_x = nu u_xx on x in [-1,1], t in [0,1]  (viscous Burgers).

    IC:  u(x,0) = -sin(pi x)
    BC:  u(-1,t) = u(1,t) = 0
    The classic PINN benchmark (Raissi et al., 2019). A sharp internal gradient
    (shock-like) forms near x=0 around t~0.5 — the same maths behind compressible flow.
    """

    name = "burgers"

    def __init__(self, nu: float = 0.01 / math.pi):
        self.nu = nu
        self.domain = Domain(-1.0, 1.0, 0.0, 1.0)

    def sample_initial(self, n, device="cpu"):
        x = _uniform(n, -1.0, 1.0, device)
        t = torch.zeros_like(x)
        u0 = -torch.sin(math.pi * x)
        return x, t, u0

    def sample_boundary(self, n, device="cpu"):
        t = _uniform(n, 0.0, 1.0, device)
        xm = -torch.ones_like(t)
        xp = torch.ones_like(t)
        x = torch.cat([xm, xp], dim=0)
        t = torch.cat([t, t], dim=0)
        u = torch.zeros_like(x)
        return x, t, u

    def residual(self, model, x, t):
        u = model(x, t)
        u_t = derivative(u, t)
        u_x = derivative(u, x)
        u_xx = derivative(u_x, x)
        return u_t + u * u_x - self.nu * u_xx


def _uniform(n: int, lo: float, hi: float, device: str) -> torch.Tensor:
    return (lo + (hi - lo) * torch.rand(n, 1, device=device)).float()


PROBLEMS = {"heat": HeatEquation, "burgers": BurgersEquation}


def build_problem(name: str) -> Problem:
    if name not in PROBLEMS:
        raise ValueError(f"Unknown problem {name!r}; choose from {list(PROBLEMS)}")
    return PROBLEMS[name]()
