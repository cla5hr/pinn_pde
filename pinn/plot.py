"""Plotting utilities (saved to PNG; no interactive display needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_solution(x, t, U_pred, U_ref, title: str, path: Path) -> Path:
    """Side-by-side heatmaps of predicted vs reference, plus the error field."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    extent = [x.min(), x.max(), t.min(), t.max()]
    for ax, data, name in zip(
        axes, [U_pred, U_ref, np.abs(U_pred - U_ref)], ["PINN", "Reference", "|error|"]
    ):
        im = ax.imshow(data, extent=extent, origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(f"{name}")
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_snapshots(x, t, U_pred, U_ref, times: List[float], title: str, path: Path) -> Path:
    """Line plots of u(x) at selected times: PINN vs reference."""
    fig, axes = plt.subplots(1, len(times), figsize=(4 * len(times), 3.5), sharey=True)
    if len(times) == 1:
        axes = [axes]
    for ax, tv in zip(axes, times):
        j = int(np.argmin(np.abs(t - tv)))
        ax.plot(x, U_ref[j], "k-", lw=2, label="reference")
        ax.plot(x, U_pred[j], "r--", lw=2, label="PINN")
        ax.set_title(f"t = {t[j]:.2f}")
        ax.set_xlabel("x")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("u")
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_loss(history: List[Dict], title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    its = [h["iter"] for h in history]
    ax.semilogy(its, [h["loss"] for h in history], label="total")
    ax.semilogy(its, [h["loss_residual"] for h in history], label="PDE residual")
    ax.semilogy(its, [h["loss_initial"] for h in history], label="initial")
    ax.semilogy(its, [h["loss_boundary"] for h in history], label="boundary")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss (log)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
