"""Benchmark datasets for the architecture experiments.

Two datasets are used deliberately: Fashion-MNIST (28x28 grayscale, low
within-class variance) and CIFAR-10 (32x32 RGB, high within-class variance).
Running the same architectures on both is what reveals whether hyperparameter
conclusions transfer -- the central question of the first half of this project.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

FASHION_MNIST_CLASSES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

CIFAR10_CLASSES = (
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
)


@dataclass
class Split:
    """A train / validation / test split with its class names."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    class_names: tuple[str, ...]

    @property
    def input_shape(self) -> tuple[int, ...]:
        return self.x_train.shape[1:]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def describe(self) -> str:
        return (
            f"train {self.x_train.shape}, val {self.x_val.shape}, "
            f"test {self.x_test.shape}, {self.num_classes} classes"
        )


def load_fashion_mnist(validation_fraction: float = 0.2, seed: int = 42) -> Split:
    """Fashion-MNIST, scaled to [0, 1] with a channel axis added.

    The official 60k/10k split is re-split so that validation and test are
    disjoint halves of a 20% holdout from the training set.
    """
    from tensorflow.keras.datasets import fashion_mnist

    (x_full, y_full), _ = fashion_mnist.load_data()
    x_full = x_full.astype("float32") / 255.0
    x_full = x_full[..., np.newaxis]

    x_train, x_rest, y_train, y_rest = train_test_split(
        x_full, y_full, test_size=validation_fraction, shuffle=True, random_state=seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, shuffle=True, random_state=seed
    )

    split = Split(
        x_train, y_train, x_val, y_val, x_test, y_test, FASHION_MNIST_CLASSES
    )
    logger.info("Fashion-MNIST: %s", split.describe())
    return split


def load_cifar10(validation_size: int = 10_000) -> Split:
    """CIFAR-10, scaled to [0, 1], with the first slice of train as validation."""
    from tensorflow.keras.datasets import cifar10

    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    split = Split(
        x_train=x_train[validation_size:],
        y_train=y_train[validation_size:].ravel(),
        x_val=x_train[:validation_size],
        y_val=y_train[:validation_size].ravel(),
        x_test=x_test,
        y_test=y_test.ravel(),
        class_names=CIFAR10_CLASSES,
    )
    logger.info("CIFAR-10: %s", split.describe())
    return split


DATASETS = {
    "fashion-mnist": load_fashion_mnist,
    "cifar10": load_cifar10,
}
