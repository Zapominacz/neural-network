"""
neural_network package exposing helpers for training a neural network that
approximates nonlinear functions such as atan(x) or cos(x).
"""

from .data import DatasetConfig, generate_dataset
from .network import NeuralNetwork
from .neurons import InputNeuron, TanhNeuron
from .plotting import plot_predictions
from .training import TrainConfig, train_network

__all__ = [
    "DatasetConfig",
    "TrainConfig",
    "generate_dataset",
    "train_network",
    "plot_predictions",
    "NeuralNetwork",
    "InputNeuron",
    "TanhNeuron",
]

