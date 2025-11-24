"""
Dataset helpers for approximating unary functions (atan, cos, etc.) with a neural
network.

The utilities here keep data-generation concerns separate from the network and
training logic so each piece stays focused and testable. Logging is intentionally
lightweight to aid tracing without overwhelming stdout.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Callable, Iterable, Literal

import numpy as np

logger = logging.getLogger(__name__)

TargetName = Literal["atan", "cos", "sin"]

TARGET_FUNCTIONS: dict[TargetName, Callable[[float], float]] = {
    "atan": math.atan,
    "cos": math.cos,
    "sin": math.sin,
}

TARGET_DEFAULT_RANGES: dict[TargetName, tuple[float, float]] = {
    "atan": (-5.0, 5.0),
    "cos": (-5.0, 5.0),
    "sin": (-math.pi, math.pi),
}

TARGET_DEFAULT_SAMPLES: dict[TargetName, int] = {
    "atan": 256,
    "cos": 256,
    "sin": 100,
}


@dataclass(slots=True)
class DatasetConfig:
    """Configuration describing how to sample a target function."""

    num_samples: int = 256
    x_min: float | None = None
    x_max: float | None = None
    noise: float = 0.0  # optional jitter applied to the target values
    target: TargetName = "atan"


Sample = tuple[list[float], list[float]]


def generate_dataset(config: DatasetConfig) -> list[Sample]:
    """Returns a list of (inputs, targets) tuples for the requested target."""

    target_fn = TARGET_FUNCTIONS[config.target]

    x_min, x_max = _resolve_range(config)
    xs = np.linspace(x_min, x_max, config.num_samples)
    dataset: list[Sample] = []

    for x in xs:
        y = target_fn(x)
        if config.noise:
            y += random.uniform(-config.noise, config.noise)
        dataset.append(([float(x)], [float(y)]))

    logger.info(
        "Generated %d %s samples in range [%f, %f] (noise=%f)",
        config.num_samples,
        config.target,
        x_min,
        x_max,
        config.noise,
    )
    return dataset


def _resolve_range(config: DatasetConfig) -> tuple[float, float]:
    default_min, default_max = TARGET_DEFAULT_RANGES[config.target]
    x_min = config.x_min if config.x_min is not None else default_min
    x_max = config.x_max if config.x_max is not None else default_max
    return x_min, x_max


def chunk_dataset(samples: list[Sample], batch_size: int) -> Iterable[list[Sample]]:
    """Simple batching helper used by the training loop."""

    for index in range(0, len(samples), batch_size):
        yield samples[index : index + batch_size]


