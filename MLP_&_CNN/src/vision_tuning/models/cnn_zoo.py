"""The CNN architecture zoo.

Each builder isolates one design decision so its effect can be read off the
results table: channel progression, kernel size, depth, pooling strategy,
residual connections, and the two extremes of parameter count. All of them take
the input shape, so the same zoo runs on Fashion-MNIST and CIFAR-10 unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

Builder = Callable[..., object]


def _sequential(layers: list, name: str):
    from tensorflow import keras

    return keras.models.Sequential(layers, name=name)


def build_baseline(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """The textbook architecture, used as the reference point."""
    from tensorflow import keras

    return _sequential(
        [
            keras.layers.Input(shape=tuple(input_shape)),
            keras.layers.Conv2D(64, 7, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_base",
    )


def build_channel_increase(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """Widening channels with depth: the conventional pyramid."""
    from tensorflow import keras

    return _sequential(
        [
            keras.layers.Input(shape=tuple(input_shape)),
            keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(128, 3, activation="relu"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(236, 3, activation="relu"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(512, 3, activation="relu"),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(512, activation="relu"),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_channel_increase",
    )


def build_channel_decrease(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """Narrowing channels with depth: the pyramid inverted, as a control."""
    from tensorflow import keras

    return _sequential(
        [
            keras.layers.Input(shape=tuple(input_shape)),
            keras.layers.Conv2D(512, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(236, 3, activation="relu"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_channel_decrease",
    )


def _baseline_with_kernel(kernel_size: int, name: str):
    def builder(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
        from tensorflow import keras

        return _sequential(
            [
                keras.layers.Input(shape=tuple(input_shape)),
                keras.layers.Conv2D(64, 7, activation="relu", padding="same"),
                keras.layers.MaxPooling2D(2),
                keras.layers.Conv2D(128, kernel_size, activation="relu", padding="same"),
                keras.layers.Conv2D(128, kernel_size, activation="relu", padding="same"),
                keras.layers.MaxPooling2D(2),
                keras.layers.Conv2D(256, kernel_size, activation="relu", padding="same"),
                keras.layers.Conv2D(256, kernel_size, activation="relu", padding="same"),
                keras.layers.MaxPooling2D(2),
                keras.layers.Flatten(),
                keras.layers.Dense(128, activation="relu"),
                keras.layers.Dropout(0.5),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dropout(0.5),
                keras.layers.Dense(num_classes, activation="softmax"),
            ],
            name=name,
        )

    builder.__doc__ = f"The baseline with {kernel_size}x{kernel_size} kernels instead of 3x3."
    return builder


def build_deep(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """Ten convolutional layers, He-initialised."""
    from tensorflow import keras

    layers = [keras.layers.Input(shape=tuple(input_shape))]
    layers += [
        keras.layers.Conv2D(24, 7, activation="relu", kernel_initializer="he_normal", padding="same"),
        keras.layers.Conv2D(24, 3, activation="relu", kernel_initializer="he_normal", padding="same"),
        keras.layers.MaxPooling2D(2),
    ]
    for filters, count in ((64, 2), (128, 3), (256, 2)):
        layers += [
            keras.layers.Conv2D(
                filters, 3, activation="relu", kernel_initializer="he_normal", padding="same"
            )
            for _ in range(count)
        ]
        if filters != 256:
            layers.append(keras.layers.MaxPooling2D(2))
    layers += [
        keras.layers.Flatten(),
        keras.layers.Dense(256, kernel_initializer="he_normal", activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(128, kernel_initializer="he_normal", activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_classes, kernel_initializer="he_normal", activation="softmax"),
    ]
    return _sequential(layers, name="cnn_deep")


def build_shallow(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """Two convolutional layers: the depth control for :func:`build_deep`."""
    from tensorflow import keras

    return _sequential(
        [
            keras.layers.Input(shape=tuple(input_shape)),
            keras.layers.Conv2D(64, 7, activation="relu", kernel_initializer="he_normal", padding="same"),
            keras.layers.Conv2D(128, 3, activation="relu", kernel_initializer="he_normal", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Flatten(),
            keras.layers.Dense(100, kernel_initializer="he_normal", activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(num_classes, kernel_initializer="he_normal", activation="softmax"),
        ],
        name="cnn_shallow",
    )


def build_residual(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """Seven residual blocks, so depth does not kill the gradient."""
    from tensorflow import keras
    from tensorflow.keras import layers as kl

    def residual_block(x, filters: int, kernel_size: int = 3):
        shortcut = x
        x = kl.Conv2D(
            filters, kernel_size, activation="relu", kernel_initializer="he_normal", padding="same"
        )(x)
        x = kl.Conv2D(
            filters, kernel_size, activation=None, kernel_initializer="he_normal", padding="same"
        )(x)
        # A 1x1 convolution projects the shortcut when the channel count changes.
        if x.shape[-1] != shortcut.shape[-1]:
            shortcut = kl.Conv2D(filters, 1, kernel_initializer="he_normal", padding="same")(shortcut)
        return kl.Activation("relu")(kl.add([x, shortcut]))

    inputs = kl.Input(shape=tuple(input_shape))
    x = kl.Conv2D(24, 7, activation="relu", kernel_initializer="he_normal", padding="same")(inputs)
    x = kl.Conv2D(24, 3, activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = kl.MaxPooling2D(2)(x)

    for filters, blocks in ((64, 2), (128, 3), (256, 2)):
        for _ in range(blocks):
            x = residual_block(x, filters=filters)
        if filters != 256:
            x = kl.MaxPooling2D(2)(x)

    x = kl.Flatten()(x)
    x = kl.Dense(256, kernel_initializer="he_normal", activation="relu")(x)
    x = kl.Dropout(0.5)(x)
    x = kl.Dense(128, kernel_initializer="he_normal", activation="relu")(x)
    x = kl.Dropout(0.5)(x)
    outputs = kl.Dense(num_classes, kernel_initializer="he_normal", activation="softmax")(x)

    return keras.models.Model(inputs=inputs, outputs=outputs, name="cnn_residual")


def build_global_pool(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """The baseline with global average pooling instead of flattening."""
    from tensorflow import keras

    return _sequential(
        [
            keras.layers.Input(shape=tuple(input_shape)),
            keras.layers.Conv2D(64, 7, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_global_pool",
    )


def build_average_pool(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """The baseline with average pooling instead of max pooling."""
    from tensorflow import keras

    return _sequential(
        [
            keras.layers.Input(shape=tuple(input_shape)),
            keras.layers.Conv2D(64, 7, activation="relu", padding="same"),
            keras.layers.AveragePooling2D(2),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.AveragePooling2D(2),
            keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
            keras.layers.AveragePooling2D(2),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_average_pool",
    )


def build_low_param(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """One 3x3 filter and a softmax: the underfitting extreme."""
    from tensorflow import keras

    return _sequential(
        [
            keras.layers.Input(shape=tuple(input_shape)),
            keras.layers.Conv2D(1, 3, activation="relu", padding="same"),
            keras.layers.Flatten(),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_low_param",
    )


def build_high_param(input_shape: Sequence[int] = (28, 28, 1), num_classes: int = 10):
    """Five wide convolutions with a single pooling layer: the overfitting extreme."""
    from tensorflow import keras

    return _sequential(
        [
            keras.layers.Input(shape=tuple(input_shape)),
            keras.layers.Conv2D(128, 7, activation="relu", padding="same"),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
            keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_high_param",
    )


#: Every architecture, by name, as used from the command line.
CNN_ZOO: dict[str, Builder] = {
    "base": build_baseline,
    "channel-increase": build_channel_increase,
    "channel-decrease": build_channel_decrease,
    "kernel-1x1": _baseline_with_kernel(1, "cnn_kernel_1x1"),
    "kernel-5x5": _baseline_with_kernel(5, "cnn_kernel_5x5"),
    "deep": build_deep,
    "shallow": build_shallow,
    "residual": build_residual,
    "global-pool": build_global_pool,
    "average-pool": build_average_pool,
    "low-param": build_low_param,
    "high-param": build_high_param,
}


def learning_rate_schedule(epoch: int) -> float:
    """Step decay used for the deep network: halve the rate every 10 epochs."""
    initial_lr = 0.1
    return initial_lr * (0.5 ** (epoch // 10))
