"""
Neuron primitives used by the function-approximation network.

The implementation mirrors the approach from the Hamza neural network blog post
while adding lightweight logging so we can introspect the forward pass when
needed.
"""

from __future__ import annotations

import logging
import math
import random
from abc import ABC, abstractmethod
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)


class Neuron(ABC):
    """Base neuron that caches its last activation to avoid repeated work."""

    def __init__(self, ancestors: Sequence["Neuron"]) -> None:
        self.ancestors = list(ancestors)
        self.bias = random.uniform(-0.5, 0.5)
        self.weights = [random.uniform(-0.5, 0.5) for _ in self.ancestors]
        self.last_activation: float | None = None
        self.last_weighted_sum: float | None = None

    def reset_cache(self) -> None:
        """Clears cached activation—used between inference calls."""
        self.last_activation = None
        self.last_weighted_sum = None

    def activate(self) -> float:
        """Runs the forward pass with memoisation."""
        if self.last_activation is not None:
            return self.last_activation

        weighted_sum = self._weighted_sum()
        activation = self.activate_function(weighted_sum)
        self.last_activation = activation
        self.last_weighted_sum = weighted_sum
        logger.debug(
            "Neuron %s activation=%f weighted_sum=%f",
            type(self).__name__,
            activation,
            weighted_sum,
        )
        return activation

    def _weighted_sum(self) -> float:
        """Returns the raw weighted input."""
        total = self.bias
        for weight, neuron in zip(self.weights, self.ancestors, strict=False):
            total += weight * neuron.activate()
        return total

    def activation_derivative(self) -> float:
        """Derivative using the cached weighted sum from the forward pass."""
        if self.last_weighted_sum is None:
            raise RuntimeError("Neuron derivative requested before activation")
        return self.activate_function_prime(self.last_weighted_sum)

    @abstractmethod
    def activate_function(self, x: float) -> float:
        """Activation function."""

    @abstractmethod
    def activate_function_prime(self, x: float) -> float:
        """Derivative of the activation function."""


class TanhNeuron(Neuron):
    """Hyperbolic tangent activation, ideal for outputs in [-1, 1]."""

    def activate_function(self, x: float) -> float:
        return math.tanh(x)

    def activate_function_prime(self, x: float) -> float:
        tanh_x = math.tanh(x)
        return 1.0 - tanh_x * tanh_x


class InputNeuron(Neuron):
    """Special-case neuron that simply holds an input value."""

    def __init__(self) -> None:
        super().__init__(ancestors=[])
        self.value: float | None = None

    def set_value(self, value: float) -> None:
        self.value = value
        self.last_activation = value

    def activate(self) -> float:
        if self.value is None:
            raise ValueError("InputNeuron has no value assigned")
        return self.value

    def activate_function(self, x: float) -> float:
        raise NotImplementedError("InputNeuron does not use an activation function")

    def activate_function_prime(self, x: float) -> float:
        raise NotImplementedError("InputNeuron does not use an activation function")

