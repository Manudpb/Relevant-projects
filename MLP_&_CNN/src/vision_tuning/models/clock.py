"""Transfer-learning heads for reading an analog clock.

All four variants share a frozen VGG16 trunk (only its last three layers train)
and differ only in how "what time is it" is posed:

* ``classification`` -- 720 classes, one per minute of the 12-hour dial.
* ``regression-decimal`` -- one output, the time as hours (1:30 -> 1.5).
* ``regression-minutes`` -- one output, the time in minutes (1:30 -> 90).
* ``multihead`` -- two softmax heads, 12 hours and 60 minutes.
* ``multihead-regression`` -- 12-way hour softmax plus one linear minute output.

The multi-head formulation wins, and the reason is structural: 720-way
classification has to learn each minute of each hour as an unrelated class,
while regression has to learn a target that jumps from 719 back to 0. Splitting
hours from minutes gives each head a small, well-posed problem.
"""

from __future__ import annotations

from enum import Enum


class ClockHead(str, Enum):
    """How the time-reading task is posed to the network."""

    CLASSIFICATION = "classification"
    REGRESSION_DECIMAL = "regression-decimal"
    REGRESSION_MINUTES = "regression-minutes"
    MULTIHEAD = "multihead"
    MULTIHEAD_REGRESSION = "multihead-regression"


def build_backbone(image_size: int, trainable_layers: int = 3):
    """VGG16 without its top, with all but the last ``trainable_layers`` frozen."""
    from tensorflow.keras.applications import VGG16

    base_model = VGG16(
        include_top=False, weights="imagenet", input_shape=(image_size, image_size, 3)
    )
    for layer in base_model.layers[:-trainable_layers]:
        layer.trainable = False
    return base_model


def build_clock_model(
    head: ClockHead = ClockHead.MULTIHEAD,
    image_size: int = 150,
    learning_rate: float = 1e-3,
    trainable_layers: int = 3,
):
    """Build and compile one of the four clock-reading models."""
    from tensorflow import keras
    from tensorflow.keras.layers import (
        BatchNormalization,
        Dense,
        Dropout,
        GlobalAveragePooling2D,
    )
    from tensorflow.keras.optimizers import Adam

    base_model = build_backbone(image_size, trainable_layers)
    shared = GlobalAveragePooling2D()(base_model.output)
    shared = Dense(512, activation="relu")(shared)
    shared = BatchNormalization()(shared)

    if head is ClockHead.MULTIHEAD:
        hour_branch = Dropout(0.5)(shared)
        hour_output = Dense(12, activation="softmax", name="hour_output")(hour_branch)

        # Minutes are the harder of the two, so that head gets extra capacity
        # and heavier dropout.
        minute_branch = Dropout(0.6)(shared)
        minute_branch = Dense(256, activation="relu")(minute_branch)
        minute_branch = BatchNormalization()(minute_branch)
        minute_branch = Dropout(0.7)(minute_branch)
        minute_output = Dense(60, activation="softmax", name="minute_output")(minute_branch)

        model = keras.models.Model(
            inputs=base_model.inputs, outputs=[hour_output, minute_output], name="clock_multihead"
        )
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss={
                "hour_output": "categorical_crossentropy",
                "minute_output": "categorical_crossentropy",
            },
            metrics={"hour_output": ["accuracy"], "minute_output": ["accuracy"]},
        )
        return model

    if head is ClockHead.MULTIHEAD_REGRESSION:
        hour_output = Dense(12, activation="softmax", name="hour_output")(Dropout(0.5)(shared))
        # Minutes as a single bounded regression output instead of 60 classes.
        minute_output = Dense(1, activation="relu", name="minute_output")(Dropout(0.6)(shared))

        model = keras.models.Model(
            inputs=base_model.inputs,
            outputs=[hour_output, minute_output],
            name="clock_multihead_regression",
        )
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss={
                "hour_output": "categorical_crossentropy",
                "minute_output": "mean_absolute_error",
            },
            metrics={"hour_output": ["accuracy"], "minute_output": ["mean_absolute_error"]},
        )
        return model

    trunk = Dropout(0.6)(shared)

    if head is ClockHead.CLASSIFICATION:
        outputs = Dense(720, activation="softmax")(trunk)
        model = keras.models.Model(
            inputs=base_model.inputs, outputs=outputs, name="clock_classification"
        )
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    outputs = Dense(1, activation="linear")(trunk)
    model = keras.models.Model(
        inputs=base_model.inputs, outputs=outputs, name=f"clock_{head.value}"
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mean_absolute_error",
        metrics=["mean_absolute_error"],
    )
    return model


def default_callbacks(checkpoint_path: str = "clock_best.keras", patience: int = 9) -> list:
    """Checkpointing, early stopping and learning-rate reduction on plateau."""
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )

    return [
        ModelCheckpoint(
            checkpoint_path, monitor="val_loss", mode="min", save_best_only=True, verbose=1
        ),
        EarlyStopping(
            monitor="val_loss", min_delta=0, patience=patience, verbose=1, restore_best_weights=True
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=3, min_lr=1e-6),
    ]
