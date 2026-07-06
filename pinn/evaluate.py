"""Evaluate a trained PINN against the exact / reference solution."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from pinn.model import MLP
from pinn.problems import BurgersEquation, HeatEquation, Problem
from pinn.reference import burgers_reference


def grid_eval(model: MLP, x: np.ndarray, t: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Predict u on the tensor-product grid (x, t); returns U with shape (len(t), len(x))."""
    model.eval()
    X, T = np.meshgrid(x, t)  # (nt, nx)
    xf = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
    tf = torch.tensor(T.reshape(-1, 1), dtype=torch.float32, device=device)
    with torch.no_grad():
        u = model(xf, tf).cpu().numpy().reshape(X.shape)
    return u


def relative_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(pred - ref) / (np.linalg.norm(ref) + 1e-12))


def reference_solution(problem: Problem, nx: int = 256, nt: int = 100
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, t, U_ref) for the problem (exact for heat, numerical for Burgers)."""
    if isinstance(problem, HeatEquation):
        x = np.linspace(0.0, 1.0, nx)
        t = np.linspace(0.0, 1.0, nt)
        X, T = np.meshgrid(x, t)
        return x, t, problem.exact(X, T)
    if isinstance(problem, BurgersEquation):
        return burgers_reference(problem.nu, nx=nx, nt=nt)
    raise ValueError(f"No reference available for problem {problem.name}")


def evaluate(problem: Problem, model: MLP, nx: int = 256, nt: int = 100,
             device: str = "cpu") -> Dict:
    x, t, U_ref = reference_solution(problem, nx, nt)
    U_pred = grid_eval(model, x, t, device)
    err = relative_l2(U_pred, U_ref)
    abs_err = float(np.max(np.abs(U_pred - U_ref)))
    return {
        "problem": problem.name,
        "relative_l2_error": round(err, 6),
        "max_abs_error": round(abs_err, 6),
        "grid": {"nx": nx, "nt": nt},
        "reference": "analytical" if isinstance(problem, HeatEquation) else "finite-difference",
    }
