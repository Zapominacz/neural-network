"""
Command-line entry point that wires together dataset generation, training, and
visualisation for function-approximation experiments (atan, cosine, sine, etc.).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .data import (
    DatasetConfig,
    TARGET_DEFAULT_SAMPLES,
    TARGET_FUNCTIONS,
    generate_dataset,
)
from .network import NeuralNetwork
from .plotting import plot_predictions
from .training import TrainConfig, train_network


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a simple neural network that approximates a target function."
    )
    parser.add_argument("--epochs", type=int, default=1_000, help="Training epochs")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="Gradient descent learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size")
    parser.add_argument("--samples", type=int, default=None, help="Number of training samples (defaults depend on target)")
    parser.add_argument("--x-min", type=float, default=None, help="Lower bound for sampled x values (defaults depend on target)")
    parser.add_argument("--x-max", type=float, default=None, help="Upper bound for sampled x values (defaults depend on target)")
    parser.add_argument("--noise", type=float, default=0.0, help="Uniform noise added to targets")
    parser.add_argument("--hidden-size", type=int, default=4, help="Hidden layer width")
    parser.add_argument("--log-level", default="INFO", help="Python logging level")
    parser.add_argument(
        "--target",
        choices=sorted(TARGET_FUNCTIONS.keys()),
        default="atan",
        help="Function the network should learn",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("artifacts/function_fit.png"),
        help="Where to store the comparison plot",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display the matplotlib figure interactively",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=100,
        help="Epoch interval for progress logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger(__name__)

    samples = args.samples
    if samples is None:
        samples = TARGET_DEFAULT_SAMPLES[args.target]

    dataset_config = DatasetConfig(
        num_samples=samples,
        x_min=args.x_min,
        x_max=args.x_max,
        noise=args.noise,
        target=args.target,
    )
    dataset = generate_dataset(dataset_config)

    network = NeuralNetwork([1, args.hidden_size, 1])
    train_config = TrainConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        log_every=args.log_every,
    )

    logger.info(
        "Starting training target=%s (epochs=%d, lr=%.4f, batch_size=%s)",
        args.target,
        train_config.epochs,
        train_config.learning_rate,
        train_config.batch_size or "full",
    )
    result = train_network(network, dataset, train_config)
    final_loss = result.loss_history[-1] if result.loss_history else float("nan")
    logger.info("Finished training. Final loss %.6f", final_loss)

    x_values = [sample[0][0] for sample in dataset]
    plot_predictions(
        network,
        x_values,
        args.plot_path,
        show=args.show_plot,
        title=f"{args.target}(x) approximation",
        target=args.target,
    )


if __name__ == "__main__":
    main()


