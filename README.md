# Physics-Informed Neural Networks (PINNs) for PDEs

**Solve partial differential equations with a neural network that learns the
*physics directly* — no mesh, no training data, just the governing equations.**

A PINN trains a network `u(x, t)` by minimising how badly it violates the PDE
(computed exactly with autograd) together with the initial and boundary conditions.
This is *scientific machine learning*, the approach behind surrogate modelling and
inverse problems in aerospace simulation and thermal analysis.

Two problems, chosen so accuracy can be **proven against a reference**, not just shown:

| Problem | Why it's here | Result vs reference |
|---------|---------------|---------------------|
| **1D heat equation** | has an exact analytical solution | **relative L2 ≈ 5e-4** |
| **1D viscous Burgers** | the classic PINN benchmark; forms a shock (compressible-flow physics) | **relative L2 ≈ 2.6%** vs FD reference |

---

## What's a PINN, in one paragraph

Normally you solve a PDE with a numerical method on a grid (finite differences/volumes,
like OpenFOAM). A PINN instead represents the solution as a neural network and trains it
so that, at thousands of sampled points, it satisfies the PDE and the conditions. The
derivatives in the PDE (`u_t`, `u_xx`, …) come *exactly* from automatic differentiation,
so there's no discretisation error in the derivatives. The loss is:

```
loss = mean(PDE_residual²) + mean(initial_condition_error²) + mean(boundary_error²)
```

No labelled solution data is used — the physics is the supervision.

---

## Results

### Heat equation — `u_t = α u_xx`
Exact solution `u = e^{-απ²t} sin(πx)`. The PINN matches it to **~0.05 % relative L2 error**.

![heat solution](results/heat/solution.png)
![heat snapshots](results/heat/snapshots.png)

### Viscous Burgers — `u_t + u u_x = ν u_xx`  (ν = 0.01/π)
A smooth initial profile steepens into a near-discontinuity (a shock) at x = 0 — the
PINN captures it without any special shock handling. The ~2.6% L2 difference is
concentrated right at the shock, where the first-order finite-difference *reference*
itself smears the gradient — so part of that error is the reference's, not the PINN's.

![burgers solution](results/burgers/solution.png)
![burgers snapshots](results/burgers/snapshots.png)

(Figures and `metrics.json` are produced by the training run and committed under
`results/`.)

---

## Architecture

```mermaid
flowchart LR
    P[problem:\nPDE residual + IC/BC] --> S[sample collocation points]
    S --> N["MLP  u(x,t)  (tanh)"]
    N --> AD[autograd:\nu_t, u_x, u_xx]
    AD --> L[loss = residual² + IC² + BC²]
    L -->|Adam| N
    N --> EV[evaluate vs exact / FD reference\nrelative L2, max error]
```

---

## Quickstart

```bash
git clone https://github.com/cla5hr/pinn-pde.git
cd pinn-pde
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # or: pip install -r requirements.txt
```

```bash
pinn run heat                    # train, evaluate, save figures to results/heat
pinn run burgers --iters 15000   # the shock benchmark
pinn evaluate-only heat          # re-evaluate a saved model
pinn list
```

Each `run` saves `model.pt`, `metrics.json`, and three figures (solution heatmaps,
time snapshots, training-loss curve). Everything is CPU-friendly; both problems
train in minutes on a laptop.

---

## Why these two problems

- **The results are verifiable.** The heat equation has an exact analytical solution,
  so the ~5e-4 relative L2 error is a hard number, not a plot that "looks right".
- **The physics is non-trivial.** Burgers' equation is the 1D cousin of the
  Navier–Stokes equations; the shock it forms is the same physics as the supersonic
  cases in [cfd-copilot](https://github.com/cla5hr/cfd-copilot) — solved here with a
  completely different, mesh-free method.
- **It's the foundation for real applications.** PINNs are used for surrogate
  modelling and inverse problems (e.g. inferring unknown coefficients from sparse
  measurements) in engineering.

---

## Configuration

Edit `TrainConfig` in `pinn/config.py` (network size, collocation counts, iterations,
loss weights).

## Tests

```bash
pytest -q
```

Checks the autograd derivatives, that the analytical solution satisfies the PDE, the
reference solver, and a fast end-to-end "the PINN actually learns" test.

## Roadmap

- L-BFGS fine-tuning after Adam (often sharpens PINN accuracy).
- 2D problems (lid-driven cavity / steady heat) and an **inverse** PINN that infers an
  unknown coefficient (e.g. viscosity) from sparse data.
- Fourier-feature networks for high-frequency solutions.
