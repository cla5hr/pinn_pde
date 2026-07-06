"""Physics-Informed Neural Networks (PINNs) for PDEs.

A small, readable framework that trains a neural network to satisfy a partial
differential equation directly — no meshing, no training data, just the physics.
The network learns u(x, t) by minimising the PDE residual (via autograd) plus the
initial and boundary conditions.

Problems included:
* 1D heat equation  - has an exact analytical solution, so accuracy is *proven*.
* 1D viscous Burgers - the classic PINN benchmark; forms a sharp gradient (shock),
  the same physics behind compressible flow.
"""

__version__ = "0.1.0"
