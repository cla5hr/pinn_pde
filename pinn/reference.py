"""A finite-difference reference solution for Burgers' equation.

The heat equation has an exact formula, but Burgers' does not, so we generate a
numerical reference to measure the PINN's accuracy against. We use an explicit
first-order **upwind** scheme for the nonlinear advection term plus central
differences for viscosity. Upwinding is essential: a naive central scheme is
unstable at the sharp gradient (shock) that Burgers' develops.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def burgers_reference(nu: float = 0.01 / math.pi, nx: int = 256, nt: int = 100,
                      cfl: float = 0.4) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, t, U) with U shape (nt, nx) for viscous Burgers on [-1,1]x[0,1]."""
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]
    u = -np.sin(math.pi * x)
    u[0] = u[-1] = 0.0

    # Stable explicit time step from advection (CFL) and diffusion limits.
    umax = max(np.abs(u).max(), 1.0)
    dt = cfl * min(dx / umax, dx * dx / (2.0 * nu))
    nsteps = int(np.ceil(1.0 / dt))
    dt = 1.0 / nsteps

    snap_t = np.linspace(0.0, 1.0, nt)
    U = np.zeros((nt, nx))
    U[0] = u
    next_idx = 1
    t = 0.0

    for _ in range(nsteps):
        up = u >= 0.0
        # Upwind first derivative: backward diff where u>=0, forward diff otherwise.
        ux = np.where(up, (u - np.roll(u, 1)) / dx, (np.roll(u, -1) - u) / dx)
        uxx = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / dx**2
        u = u + dt * (-u * ux + nu * uxx)
        u[0] = u[-1] = 0.0  # Dirichlet BCs
        t += dt
        while next_idx < nt and t >= snap_t[next_idx] - 1e-12:
            U[next_idx] = u
            next_idx += 1

    while next_idx < nt:  # fill any remaining snapshots
        U[next_idx] = u
        next_idx += 1
    return x, snap_t, U
