"""
Neural network container that wires up neurons into fully connected layers.

The implementation mirrors the minimal network described in Hamza's article,
using `InputNeuron` instances for the input layer and any provided neuron type
for hidden/output layers. Logging is intentionally verbose so we can trace
forward passes and catch misconfigurations early.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Sequence, TypeVar

from .neurons import InputNeuron, Neuron, TanhNeuron

logger = logging.getLogger(__name__)

TNeuron = TypeVar("TNeuron", bound=Neuron)


@dataclass(slots=True)
class LayerConfig:
    """Declarative layer description."""

    size: int


class NeuralNetwork:
    """Simple fully connected feed-forward neural network."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        neuron_type: type[TNeuron] = TanhNeuron,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("Network must include at least input and output layers")

        self.neuron_type = neuron_type
        self.layers: list[list[Neuron]] = []
        self._build_layers(layer_sizes)

    def _build_layers(self, layer_sizes: Sequence[int]) -> None:
        input_size = layer_sizes[0]
        input_layer = [InputNeuron() for _ in range(input_size)]
        self.layers.append(input_layer)
        prev_layer: Sequence[Neuron] = input_layer

        for size in layer_sizes[1:]:
            if size <= 0:
                raise ValueError("Layer sizes must be positive integers")
            layer = [self.neuron_type(prev_layer) for _ in range(size)]
            self.layers.append(layer)
            prev_layer = layer

        logger.info(
            "Initialized neural network with layers: %s",
            " -> ".join(str(size) for size in layer_sizes),
        )

    @property
    def input_layer(self) -> list[InputNeuron]:
        return [neuron for neuron in self.layers[0] if isinstance(neuron, InputNeuron)]  # type: ignore[return-value]

    @property
    def output_layer(self) -> list[Neuron]:
        return self.layers[-1]

    def infer(self, inputs: Sequence[float]) -> list[float]:
        """Runs a forward pass and returns the output layer activations."""
        self._set_inputs(inputs)
        self._reset_caches()
        outputs = [neuron.activate() for neuron in self.output_layer]
        logger.debug("Inference inputs=%s outputs=%s", inputs, outputs)
        return outputs

    def _set_inputs(self, inputs: Sequence[float]) -> None:
        if len(inputs) != len(self.input_layer):
            raise ValueError(
                f"Expected {len(self.input_layer)} inputs, received {len(inputs)}"
            )
        for neuron, value in zip(self.input_layer, inputs, strict=False):
            neuron.set_value(value)

    def _reset_caches(self) -> None:
        for layer in self.layers[1:]:
            for neuron in layer:
                neuron.reset_cache()

    def layers_iter(self) -> Iterable[list[Neuron]]:
        """Public iterator primarily used by the training utilities."""
        return iter(self.layers)


