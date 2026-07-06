import math

import numpy as np

from pinn.problems import BurgersEquation, HeatEquation, build_problem


def test_build_problem():
    assert isinstance(build_problem("heat"), HeatEquation)
    assert isinstance(build_problem("burgers"), BurgersEquation)


def test_heat_exact_ic_and_bc():
    p = HeatEquation(alpha=0.1)
    x = np.linspace(0, 1, 50)
    # IC: u(x,0) = sin(pi x)
    assert np.allclose(p.exact(x, np.zeros_like(x)), np.sin(math.pi * x))
    # BC: u(0,t)=u(1,t)=0
    t = np.linspace(0, 1, 20)
    assert np.allclose(p.exact(np.zeros_like(t), t), 0.0, atol=1e-7)
    assert np.allclose(p.exact(np.ones_like(t), t), 0.0, atol=1e-6)


def test_heat_exact_satisfies_pde_numerically():
    # Verify u_t = alpha u_xx for the analytical solution via finite differences.
    p = HeatEquation(alpha=0.1)
    x, t, h = 0.4, 0.3, 1e-4
    u = p.exact
    u_t = (u(x, t + h) - u(x, t - h)) / (2 * h)
    u_xx = (u(x + h, t) - 2 * u(x, t) + u(x - h, t)) / h**2
    assert abs(u_t - p.alpha * u_xx) < 1e-3


def test_sampling_shapes_and_bounds():
    p = BurgersEquation()
    x, t = p.sample_interior(100)
    assert x.shape == (100, 1) and t.shape == (100, 1)
    assert float(x.detach().min()) >= -1.0 and float(x.detach().max()) <= 1.0
    xb, tb, ub = p.sample_boundary(50)
    assert ub.abs().max() == 0.0  # Dirichlet zero
