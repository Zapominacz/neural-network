"""
Training utilities that encapsulate the backpropagation routine from Hamza's
article, adapted to fit our modular code structure.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Sequence

from .network import NeuralNetwork
from .neurons import Neuron

logger = logging.getLogger(__name__)

Sample = tuple[Sequence[float], Sequence[float]]


@dataclass(slots=True)
class TrainConfig:
    """User-facing training configuration."""

    epochs: int = 1_000
    learning_rate: float = 0.01
    batch_size: int | None = None  # falls back to full-batch gradient descent
    log_every: int = 100


@dataclass(slots=True)
class TrainingResult:
    """Container returned by `train_network` for downstream inspection."""

    loss_history: list[float] = field(default_factory=list)


def train_network(
    network: NeuralNetwork,
    dataset: Sequence[Sample],
    config: TrainConfig,
) -> TrainingResult:
    """Trains the provided network and returns loss history for plotting."""

    samples = list(dataset)
    loss_history: list[float] = []

    for epoch in range(1, config.epochs + 1):
        random.shuffle(samples)
        epoch_loss = _run_epoch(network, samples, config)
        loss_history.append(epoch_loss)

        if epoch % config.log_every == 0 or epoch == 1 or epoch == config.epochs:
            logger.info("Epoch %d/%d loss %.6f", epoch, config.epochs, epoch_loss)

    return TrainingResult(loss_history=loss_history)


def _run_epoch(network: NeuralNetwork, samples: Sequence[Sample], config: TrainConfig) -> float:
    """Runs a single epoch and returns the average loss."""

    batch_size = config.batch_size or len(samples)
    total_loss = 0.0
    num_batches = 0

    for batch_start in range(0, len(samples), batch_size):
        batch = samples[batch_start : batch_start + batch_size]
        batch_loss = _train_batch(network, batch, config.learning_rate)
        total_loss += batch_loss
        num_batches += 1

    return total_loss / max(1, num_batches)


def _train_batch(
    network: NeuralNetwork,
    batch: Sequence[Sample],
    learning_rate: float,
) -> float:
    """Processes a batch sequentially, returning the average loss."""

    batch_loss = 0.0
    for inputs, targets in batch:
        batch_loss += _train_sample(network, inputs, targets, learning_rate)
    return batch_loss / max(1, len(batch))


def _train_sample(
    network: NeuralNetwork,
    inputs: Sequence[float],
    targets: Sequence[float],
    learning_rate: float,
) -> float:
    """Forward + backward pass for a single training sample."""

    outputs = network.infer(inputs)
    output_layer = network.output_layer

    if len(targets) != len(output_layer):
        raise ValueError("Target vector size does not match output layer size")

    output_errors = [target - output for target, output in zip(targets, outputs, strict=False)]
    loss = sum(error * error for error in output_errors) / len(output_errors)

    deltas = [_calculate_output_deltas(output_layer, output_errors)]
    _propagate_hidden_deltas(network, deltas)
    _update_weights(network, deltas, learning_rate)

    return loss


def _calculate_output_deltas(layer: Sequence[Neuron], errors: Sequence[float]) -> list[float]:
    """Computes the delta term for each neuron in the output layer."""

    return [error * neuron.activation_derivative() for neuron, error in zip(layer, errors, strict=False)]


def _propagate_hidden_deltas(network: NeuralNetwork, deltas: list[list[float]]) -> None:
    """Backpropagates deltas from output to the first hidden layer."""

    layers = network.layers[:-1]  # exclude output layer that already has deltas
    for layer_idx in range(len(layers) - 1, 0, -1):
        current_layer = layers[layer_idx]
        next_layer = network.layers[layer_idx + 1]
        next_deltas = deltas[0]

        current_deltas: list[float] = []
        for neuron_idx, neuron in enumerate(current_layer):
            downstream = 0.0
            for next_neuron_idx, next_neuron in enumerate(next_layer):
                downstream += next_deltas[next_neuron_idx] * next_neuron.weights[neuron_idx]
            current_deltas.append(downstream * neuron.activation_derivative())

        deltas.insert(0, current_deltas)


def _update_weights(network: NeuralNetwork, deltas: list[list[float]], learning_rate: float) -> None:
    """Applies gradient descent using the deltas computed via backpropagation."""

    for layer_idx in range(1, len(network.layers)):
        layer = network.layers[layer_idx]
        prev_layer = network.layers[layer_idx - 1]
        layer_deltas = deltas[layer_idx - 1]

        for neuron_idx, neuron in enumerate(layer):
            delta = layer_deltas[neuron_idx]

            for weight_idx, ancestor in enumerate(prev_layer):
                activation = ancestor.activate()
                gradient = delta * activation
                neuron.weights[weight_idx] += learning_rate * gradient

            neuron.bias += learning_rate * delta

    logger.debug("Updated weights using learning_rate=%f", learning_rate)


