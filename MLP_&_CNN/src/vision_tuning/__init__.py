"""Systematic MLP and CNN architecture tuning, plus a clock-reading CNN."""

from .data import load_cifar10, load_fashion_mnist
from .experiments import run_clock, run_cnn_zoo, run_mlp_sweep
from .metrics import mean_common_sense_difference

__all__ = [
    "load_cifar10",
    "load_fashion_mnist",
    "mean_common_sense_difference",
    "run_clock",
    "run_cnn_zoo",
    "run_mlp_sweep",
]
