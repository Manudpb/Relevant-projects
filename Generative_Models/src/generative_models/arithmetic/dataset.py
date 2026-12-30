"""The arithmetic sequence-to-sequence dataset.

Every pair of integers 0-99 is combined with ``+`` and ``-`` into a query, in
two modalities at once:

* **text**: ``'51+21'`` -> ``' 72'`` (padded to fixed length)
* **image**: a stack of 5 MNIST digits/operator images -> a stack of 3 images

The operator images are drawn with OpenCV rather than taken from a dataset, with
randomised endpoints so the model cannot memorise one fixed glyph.

Characters are one-hot encoded over a 13-symbol vocabulary (digits, ``+``,
``-``, space), so the same encoding serves inputs and targets.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

#: Digits, both operators and the padding space.
UNIQUE_CHARACTERS = "0123456789+- "
HIGHEST_INTEGER = 99
MAX_QUERY_LENGTH = 5  # two 2-digit integers and an operator
MAX_ANSWER_LENGTH = 3  # the longest answer is '-98'


def generate_operator_images(number_of_images: int = 50, sign: str = "-") -> np.ndarray:
    """Draw ``number_of_images`` 28x28 operator glyphs with jittered endpoints."""
    import cv2

    images = np.zeros([number_of_images, 28, 28])
    x = np.random.randint(12, 16, (number_of_images, 2))
    y1 = np.random.randint(6, 10, number_of_images)
    y2 = np.random.randint(18, 22, number_of_images)

    for i in range(number_of_images):
        cv2.line(images[i], (y1[i], x[i, 0]), (y2[i], x[i, 1]), (255, 0, 0), 2, cv2.LINE_AA)
        if sign == "+":
            cv2.line(images[i], (x[i, 0], y1[i]), (x[i, 1], y2[i]), (255, 0, 0), 2, cv2.LINE_AA)
    return images


def pad(value, max_len: int = 3, pad_right: bool = False) -> str:
    """Pad ``value`` to ``max_len`` characters with spaces."""
    text = str(value)
    padding = " " * (max_len - len(text))
    return text + padding if pad_right else padding + text


def create_data(
    highest_integer: int = HIGHEST_INTEGER, operators: tuple[str, ...] = ("+", "-")
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(X_text, X_image, y_text, y_image)`` for every operand pair.

    Image pixel values come back scaled to [0, 1]; digit images are sampled at
    random from MNIST, so repeated runs see different handwriting.
    """
    import tensorflow as tf

    (mnist_images, mnist_labels), _ = tf.keras.datasets.mnist.load_data()

    image_mapping = {
        character: mnist_images[mnist_labels == digit]
        for digit, character in enumerate(UNIQUE_CHARACTERS[:10])
    }
    image_mapping["-"] = generate_operator_images(sign="-")
    image_mapping["+"] = generate_operator_images(sign="+")
    image_mapping[" "] = np.zeros([1, 28, 28])

    def render(text: str) -> np.ndarray:
        frames = []
        for character in text:
            candidates = image_mapping[character]
            frames.append(candidates[np.random.randint(0, len(candidates))].squeeze())
        return np.stack(frames)

    queries, query_images, answers, answer_images = [], [], [], []

    for left in range(highest_integer + 1):
        for right in range(highest_integer + 1):
            for operator in operators:
                query = pad(f"{left}{operator}{right}", MAX_QUERY_LENGTH, pad_right=True)
                result = left + right if operator == "+" else left - right
                answer = pad(result, MAX_ANSWER_LENGTH, pad_right=True)

                queries.append(query)
                query_images.append(render(query))
                answers.append(answer)
                answer_images.append(render(answer))

    logger.info("Created %d query/answer pairs", len(queries))
    return (
        np.stack(queries),
        np.stack(query_images) / 255.0,
        np.stack(answers),
        np.stack(answer_images) / 255.0,
    )


def encode_labels(labels: np.ndarray) -> np.ndarray:
    """One-hot encode an array of equal-length strings."""
    char_map = {character: index for index, character in enumerate(UNIQUE_CHARACTERS)}
    length = len(labels[0])
    one_hot = np.zeros([len(labels), length, len(UNIQUE_CHARACTERS)])

    for i, label in enumerate(labels):
        for j, character in enumerate(label):
            one_hot[i, j, char_map[character]] = 1
    return one_hot


def decode_labels(one_hot: np.ndarray) -> str:
    """Turn a one-hot (or softmax) sequence back into a string."""
    return "".join(UNIQUE_CHARACTERS[index] for index in np.argmax(one_hot, axis=1))


def decode_batch(predictions: np.ndarray) -> list[str]:
    """Decode a batch of predicted sequences."""
    return [decode_labels(prediction) for prediction in predictions]
