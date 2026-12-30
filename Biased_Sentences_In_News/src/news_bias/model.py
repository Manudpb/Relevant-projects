"""The BERT classifier used for the bias classification task.

The model is a thin head on a TF Hub BERT encoder: preprocessing layer ->
encoder -> dropout -> dense softmax over the bias classes. Only ~2k of the
~28.8M parameters belong to the head, so effectively this fine-tunes a
pretrained encoder on a few dozen articles -- which is why a small BERT variant
(L-4, H-512, A-8) is used rather than BERT-base.
"""

from __future__ import annotations

import logging

import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text  # noqa: F401 - registers the ops the preprocessing layer needs

logger = logging.getLogger(__name__)

#: The encoder used in the reported experiments.
DEFAULT_ENCODER = "small_bert/bert_en_uncased_L-4_H-512_A-8"

#: Shorthand name -> TF Hub encoder handle. Extend as needed.
ENCODER_HANDLES = {
    "bert_en_uncased_L-12_H-768_A-12": "https://tfhub.dev/tensorflow/bert_en_uncased_L-12_H-768_A-12/3",
    "bert_en_cased_L-12_H-768_A-12": "https://tfhub.dev/tensorflow/bert_en_cased_L-12_H-768_A-12/3",
    "small_bert/bert_en_uncased_L-2_H-128_A-2": "https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-2_H-128_A-2/1",
    "small_bert/bert_en_uncased_L-4_H-256_A-4": "https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-256_A-4/1",
    "small_bert/bert_en_uncased_L-4_H-512_A-8": "https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-512_A-8/1",
    "small_bert/bert_en_uncased_L-8_H-512_A-8": "https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-8_H-512_A-8/1",
    "small_bert/bert_en_uncased_L-12_H-768_A-12": "https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-12_H-768_A-12/1",
    "albert_en_base": "https://tfhub.dev/tensorflow/albert_en_base/2",
    "electra_small": "https://tfhub.dev/google/electra_small/2",
    "electra_base": "https://tfhub.dev/google/electra_base/2",
}

#: Each encoder family needs its matching preprocessing model.
PREPROCESS_HANDLES = {
    "bert_en_uncased": "https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3",
    "bert_en_cased": "https://tfhub.dev/tensorflow/bert_en_cased_preprocess/3",
    "bert_multi_cased": "https://tfhub.dev/tensorflow/bert_multi_cased_preprocess/3",
    "albert_en": "https://tfhub.dev/tensorflow/albert_en_preprocess/3",
}


def resolve_handles(encoder_name: str = DEFAULT_ENCODER) -> tuple[str, str]:
    """Return the ``(encoder, preprocessor)`` TF Hub handles for ``encoder_name``."""
    try:
        encoder = ENCODER_HANDLES[encoder_name]
    except KeyError:
        raise ValueError(
            f"Unknown encoder {encoder_name!r}; choose from {sorted(ENCODER_HANDLES)}"
        ) from None

    if "albert" in encoder_name:
        preprocessor = PREPROCESS_HANDLES["albert_en"]
    elif "multi_cased" in encoder_name:
        preprocessor = PREPROCESS_HANDLES["bert_multi_cased"]
    elif "en_cased" in encoder_name:
        preprocessor = PREPROCESS_HANDLES["bert_en_cased"]
    else:
        preprocessor = PREPROCESS_HANDLES["bert_en_uncased"]

    logger.info("Encoder: %s", encoder)
    logger.info("Preprocessor: %s", preprocessor)
    return encoder, preprocessor


def build_classifier(
    num_classes: int = 4,
    encoder_name: str = DEFAULT_ENCODER,
    dropout: float = 0.1,
) -> tf.keras.Model:
    """Build the text-in / class-probabilities-out classifier.

    The model takes raw strings: tokenisation happens inside the graph, so no
    separate preprocessing step is needed at inference time.
    """
    encoder_handle, preprocess_handle = resolve_handles(encoder_name)

    text_input = tf.keras.layers.Input(shape=(), dtype=tf.string, name="text")
    encoder_inputs = hub.KerasLayer(preprocess_handle, name="preprocessing")(text_input)
    outputs = hub.KerasLayer(encoder_handle, trainable=True, name="BERT_encoder")(
        encoder_inputs
    )

    net = tf.keras.layers.Dropout(dropout)(outputs["pooled_output"])
    net = tf.keras.layers.Dense(num_classes, activation="softmax", name="classifier")(net)
    return tf.keras.Model(text_input, net, name="bias_classifier")


def compile_classifier(
    model: tf.keras.Model, learning_rate: float = 1e-5
) -> tf.keras.Model:
    """Compile with the settings used in the experiments (Adam, 1e-5, sparse CE)."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )
    return model
