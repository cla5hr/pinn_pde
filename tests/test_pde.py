import torch

from pinn.pde import derivative


def test_first_and_second_derivative():
    x = torch.linspace(0.1, 1.0, 10).reshape(-1, 1).requires_grad_(True)
    u = x**3
    du = derivative(u, x)              # 3x^2
    d2u = derivative(du, x)           # 6x
    assert torch.allclose(du, 3 * x**2, atol=1e-5)
    assert torch.allclose(d2u, 6 * x, atol=1e-5)


def test_partial_derivatives_two_inputs():
    x = torch.linspace(0.1, 1.0, 8).reshape(-1, 1).requires_grad_(True)
    t = torch.linspace(0.1, 1.0, 8).reshape(-1, 1).requires_grad_(True)
    u = x**2 + 3 * t           # u_x = 2x, u_t = 3
    assert torch.allclose(derivative(u, x), 2 * x, atol=1e-5)
    assert torch.allclose(derivative(u, t), 3 * torch.ones_like(t), atol=1e-5)
