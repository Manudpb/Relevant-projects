"""The analog-clock dataset: loading, augmentation and label encodings.

The dataset is ~18,000 grayscale 150x150 clock faces with ``(hour, minute)``
labels. Two preparation steps matter:

* **Heavy augmentation.** Rotating a clock face changes what time it shows, so
  augmentation cannot rotate freely *across* labels -- instead each label group
  is augmented separately, keeping its label, which teaches orientation
  invariance of the *image* without corrupting the target.
* **Grayscale to RGB.** VGG16 expects three channels, so the single channel is
  replicated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

MINUTES_PER_DIAL = 720


@dataclass
class ClockSplit:
    """Images and ``(hour, minute)`` labels, split three ways."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray

    @property
    def image_size(self) -> int:
        return int(self.x_train.shape[1])


def load_clock_data(data_dir: str | Path, seed: int = 42) -> ClockSplit:
    """Load ``images.npy`` / ``labels.npy`` and split 60 / 20 / 20."""
    data_dir = Path(data_dir)
    images = np.load(data_dir / "images.npy")
    labels = np.load(data_dir / "labels.npy")
    logger.info("Loaded %d clock images of shape %s", len(images), images.shape[1:])

    x_train, x_rest, y_train, y_rest = train_test_split(
        images, labels, test_size=0.4, random_state=seed, shuffle=True
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=seed, shuffle=True
    )
    return ClockSplit(x_train, y_train, x_val, y_val, x_test, y_test)


def augment_per_label(
    images: np.ndarray, labels: np.ndarray, scale_factor: int = 25, batch_size: int = 25
) -> tuple[np.ndarray, np.ndarray]:
    """Grow the training set ``scale_factor`` times, label group by label group.

    Each group of identically-labelled images is augmented on its own (rotation,
    zoom 90-110%, up to 15% shear) so the generated images keep that label.
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    grouped: dict[tuple[int, int], list[int]] = {}
    for index, (hour, minute) in enumerate(labels):
        grouped.setdefault((int(hour), int(minute)), []).append(index)

    with_channel = images.reshape(images.shape + (1,))
    generator = ImageDataGenerator(
        rotation_range=360,
        zoom_range=[0.9, 1.1],
        shear_range=15,
        data_format="channels_last",
        dtype=np.uint8,
    )

    augmented_images: list[np.ndarray] = []
    augmented_labels: list[tuple[int, int]] = []

    for label, indices in grouped.items():
        flow = generator.flow(with_channel[indices], batch_size=batch_size)
        for batch_index, batch in enumerate(flow):
            augmented_images.extend(batch)
            augmented_labels.extend([label] * len(batch))
            if batch_index >= scale_factor - 1:
                break

    logger.info(
        "Augmented %d images into %d (x%d over %d label groups)",
        len(images),
        len(augmented_images),
        scale_factor,
        len(grouped),
    )
    return np.squeeze(np.array(augmented_images)), np.array(augmented_labels)


def to_rgb(images: np.ndarray):
    """Replicate the grayscale channel three times, as VGG16 expects."""
    import tensorflow as tf

    tensor = tf.convert_to_tensor(images, dtype=tf.uint8)
    if tensor.shape.rank == 3:
        tensor = tf.expand_dims(tensor, axis=-1)
    return tf.image.grayscale_to_rgb(tensor)


# --- label encodings ------------------------------------------------------


def to_minutes(labels: np.ndarray) -> np.ndarray:
    """``(hour, minute)`` -> minutes since 12:00 (1:30 -> 90)."""
    _check_pairs(labels)
    return labels[:, 0] * 60 + labels[:, 1]


def to_decimal_hours(labels: np.ndarray) -> np.ndarray:
    """``(hour, minute)`` -> decimal hours (1:30 -> 1.5)."""
    _check_pairs(labels)
    return labels[:, 0] + labels[:, 1] / 60


def decimal_to_minutes(decimal_labels: np.ndarray) -> np.ndarray:
    """Decimal hours -> minutes since 12:00."""
    return np.asarray(decimal_labels, dtype=float) * 60


def to_class_index(labels: np.ndarray) -> np.ndarray:
    """``(hour, minute)`` -> a class index in ``[0, 720)``."""
    return to_minutes(labels)


def one_hot_heads(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(hour, minute)`` -> one-hot hour (12) and minute (60) targets."""
    from tensorflow.keras.utils import to_categorical

    _check_pairs(labels)
    return (
        to_categorical(labels[:, 0], num_classes=12),
        to_categorical(labels[:, 1], num_classes=60),
    )


def _check_pairs(labels: np.ndarray) -> None:
    if labels.ndim != 2 or labels.shape[1] != 2:
        raise ValueError(
            f"Labels must have shape (n_samples, 2) of (hour, minute); got {labels.shape}"
        )
