import math

import numpy as np

from pinn.evaluate import grid_eval, relative_l2
from pinn.model import MLP
from pinn.reference import burgers_reference


def test_burgers_reference_shapes_and_ic():
    x, t, U = burgers_reference(nu=0.01 / math.pi, nx=128, nt=50)
    assert U.shape == (50, 128)
    # Initial condition u(x,0) = -sin(pi x)
    assert np.allclose(U[0], -np.sin(math.pi * x), atol=1e-6)
    # Solution stays bounded.
    assert np.abs(U).max() <= 1.01


def test_relative_l2_zero_when_equal():
    a = np.random.rand(5, 5)
    assert relative_l2(a, a) == 0.0


def test_grid_eval_shape():
    model = MLP(hidden_layers=[8, 8])
    x = np.linspace(0, 1, 20)
    t = np.linspace(0, 1, 10)
    U = grid_eval(model, x, t)
    assert U.shape == (10, 20)
