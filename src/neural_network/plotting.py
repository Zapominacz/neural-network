"""
Visualization helpers that compare the trained network's predictions with the
ground-truth target curve (atan, cos, etc.).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt

from .data import TARGET_FUNCTIONS, TargetName
from .network import NeuralNetwork

logger = logging.getLogger(__name__)


def plot_predictions(
    network: NeuralNetwork,
    x_values: Sequence[float],
    output_path: Path,
    *,
    show: bool = False,
    title: str = "Function approximation",
    target: TargetName = "atan",
) -> None:
    """Creates a matplotlib figure comparing predictions vs ground truth."""

    predictions = [network.infer([x])[0] for x in x_values]
    actuals_fn = TARGET_FUNCTIONS[target]
    actuals = [actuals_fn(x) for x in x_values]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_values, actuals, label=f"{target}(x)", color="steelblue")
    ax.plot(x_values, predictions, label="NN prediction", color="darkorange")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("value")
    ax.legend()
    ax.grid(alpha=0.3)

    tick_positions = [-math.pi, -math.pi / 2, math.pi / 2, math.pi]
    tick_labels = ["-π", "-π/2", "π/2", "π"]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    logger.info("Saved plot to %s", output_path)

    if show:
        plt.show()

    plt.close(fig)


