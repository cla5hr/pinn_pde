"""Training configuration for PINNs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class TrainConfig:
    # Network
    hidden_layers: List[int] = field(default_factory=lambda: [64, 64, 64, 64])
    activation: str = "tanh"

    # Collocation sampling
    n_interior: int = 10000   # PDE residual points
    n_boundary: int = 200     # per boundary
    n_initial: int = 400      # initial-condition points

    # Optimisation
    iterations: int = 8000
    lr: float = 1.0e-3
    # Loss weights for (residual, initial, boundary).
    w_residual: float = 1.0
    w_initial: float = 1.0
    w_boundary: float = 1.0

    seed: int = 0
    log_every: int = 1000
    results_dir: Path = PROJECT_DIR / "results"
