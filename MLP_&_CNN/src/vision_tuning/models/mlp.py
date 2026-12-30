"""MLP architectures for the parameter-count sweep.

The sweep is deliberately "tabula rasa": models range from 1,600 parameters
(a single 2-unit hidden layer) to 11.3M (15 hidden layers), each with three
regularisation settings. Plotting test loss against parameter count across that
whole range is what exposes the U-shape -- too few parameters underfit, too many
overfit, and regularisation shifts where the minimum sits.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum


class Regularization(str, Enum):
    """Regularisation applied to every hidden layer."""

    NONE = "none"
    L2 = "l2"
    DROPOUT = "dropout"


#: Hidden-layer widths swept in the main comparison.
SWEEP_WIDTHS: tuple[tuple[int, ...], ...] = (
    (100,),
    (100, 300),
    (100, 200, 300, 400, 500),
)

#: Deliberately tiny models, to find the underfitting end of the curve.
LOW_PARAMETER_WIDTHS: tuple[tuple[int, ...], ...] = ((10,), (5,), (2,))

#: Deliberately huge models, to find the overfitting end.
HIGH_PARAMETER_WIDTHS: tuple[tuple[int, ...], ...] = (
    tuple(range(100, 1300, 100)),  # 12 hidden layers, ~5.8M parameters
    tuple(range(100, 1600, 100)),  # 15 hidden layers, ~11.3M parameters
)

#: The three best Fashion-MNIST architectures, re-used on CIFAR-10.
BEST_ON_FASHION_MNIST: tuple[tuple[tuple[int, ...], Regularization], ...] = (
    ((100, 300), Regularization.NONE),
    ((100,), Regularization.NONE),
    ((100,), Regularization.DROPOUT),
)


def build_mlp(
    widths: Sequence[int],
    regularization: Regularization = Regularization.NONE,
    input_shape: Sequence[int] = (28, 28, 1),
    num_classes: int = 10,
    l2_strength: float = 0.01,
    dropout_rate: float = 0.2,
):
    """Build a flatten -> dense stack -> softmax classifier."""
    from tensorflow import keras

    name = (
        f"mlp_{len(widths)}_hidden_{regularization.value}"
        f"_{'x'.join(str(width) for width in widths)}"
    )
    model = keras.models.Sequential(name=name)
    model.add(keras.layers.Input(shape=tuple(input_shape)))
    model.add(keras.layers.Flatten())

    for width in widths:
        if regularization is Regularization.DROPOUT:
            model.add(keras.layers.Dropout(rate=dropout_rate))
        if regularization is Regularization.L2:
            model.add(
                keras.layers.Dense(
                    width,
                    activation="relu",
                    kernel_initializer="he_normal",
                    kernel_regularizer=keras.regularizers.l2(l2_strength),
                )
            )
        else:
            model.add(keras.layers.Dense(width, activation="relu"))

    model.add(keras.layers.Dense(num_classes, activation="softmax"))
    return model
