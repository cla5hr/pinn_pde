"""A fast end-to-end check that a PINN actually learns the physics."""

from pinn.config import TrainConfig
from pinn.evaluate import evaluate
from pinn.problems import HeatEquation
from pinn.train import train


def test_heat_pinn_learns():
    cfg = TrainConfig(
        hidden_layers=[20, 20],
        n_interior=1500,
        n_initial=100,
        n_boundary=50,
        iterations=600,
        log_every=200,
    )
    result = train(HeatEquation(alpha=0.1), cfg, verbose=False)

    # Loss should drop substantially from the start.
    assert result.history[-1]["loss"] < result.history[0]["loss"] * 0.5

    # And the solution should be in the right ballpark vs the exact solution.
    metrics = evaluate(HeatEquation(alpha=0.1), result.model, nx=64, nt=40)
    assert metrics["relative_l2_error"] < 0.25
