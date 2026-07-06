"""Command-line interface: train a PINN, evaluate it, and save figures."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import typer
from rich.console import Console
from rich.table import Table

from pinn.config import TrainConfig
from pinn.evaluate import evaluate, grid_eval, reference_solution
from pinn.plot import plot_loss, plot_snapshots, plot_solution
from pinn.problems import build_problem
from pinn.train import train

app = typer.Typer(add_completion=False, help="Physics-Informed Neural Networks for PDEs.")
console = Console()

SNAPSHOT_TIMES = {"heat": [0.0, 0.25, 0.75], "burgers": [0.0, 0.5, 0.9]}


@app.command()
def run(
    problem: str = typer.Argument("burgers", help="heat | burgers"),
    iters: int = typer.Option(8000, help="training iterations"),
    out: Path = typer.Option(Path("results"), help="output directory"),
):
    """Train a PINN on PROBLEM, evaluate against the reference, and save figures."""
    prob = build_problem(problem)
    cfg = TrainConfig(iterations=iters)
    console.print(f"[bold]Training PINN[/] on the [cyan]{problem}[/] equation "
                  f"({iters} iters)...")
    result = train(prob, cfg, verbose=True)

    metrics = evaluate(prob, result.model)
    metrics["final_train_loss"] = round(result.final_loss, 8)
    metrics["hidden_layers"] = cfg.hidden_layers

    out_dir = Path(out) / problem
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(result.model.state_dict(), out_dir / "model.pt")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Figures
    x, t, U_ref = reference_solution(prob)
    U_pred = grid_eval(result.model, x, t)
    title = f"{problem} equation"
    plot_solution(x, t, U_pred, U_ref, title, out_dir / "solution.png")
    plot_snapshots(x, t, U_pred, U_ref, SNAPSHOT_TIMES.get(problem, [0.0, 0.5, 0.9]),
                   title, out_dir / "snapshots.png")
    plot_loss(result.history, f"{title} — training loss", out_dir / "loss.png")

    _print_metrics(metrics)
    console.print(f"[green]Saved model + figures to[/] {out_dir}")


@app.command()
def evaluate_only(
    problem: str = typer.Argument("burgers"),
    model_path: Path = typer.Option(None, help="path to model.pt (default: results/<problem>/model.pt)"),
):
    """Evaluate a previously trained model."""
    from pinn.model import MLP

    prob = build_problem(problem)
    cfg = TrainConfig()
    path = model_path or Path("results") / problem / "model.pt"
    model = MLP(hidden_layers=cfg.hidden_layers, activation=cfg.activation)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    _print_metrics(evaluate(prob, model))


@app.command("list")
def list_problems():
    """List available PDE problems."""
    for name in ("heat", "burgers"):
        console.print(f"  • {name}")


def _print_metrics(metrics: dict) -> None:
    t = Table(title=f"PINN results: {metrics['problem']}")
    t.add_column("metric")
    t.add_column("value")
    for k in ("relative_l2_error", "max_abs_error", "reference", "final_train_loss"):
        if k in metrics:
            t.add_row(k, str(metrics[k]))
    console.print(t)


if __name__ == "__main__":
    app()
