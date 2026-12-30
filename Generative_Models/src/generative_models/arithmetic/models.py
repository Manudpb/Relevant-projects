"""Encoder-decoder architectures for the three input/output modalities.

All of them follow the same shape -- encode the query into a single vector,
``RepeatVector`` it once per output step, decode -- and differ in what reads the
input and what writes the output:

* **text to text**: LSTM encoder, LSTM decoder, softmax per character.
* **image to text**: the encoder is either a flattened-pixel LSTM or a
  ``ConvLSTM2D`` that keeps the spatial structure, in one- and multi-layer forms.
* **text to image**: five decoder designs, from transposed convolutions to a
  per-digit branched model to a pure ConvLSTM stack, plus a two-part model that
  freezes a trained text-to-text encoder and learns only an image decoder.
"""

from __future__ import annotations

from .dataset import MAX_ANSWER_LENGTH, UNIQUE_CHARACTERS

VOCABULARY_SIZE = len(UNIQUE_CHARACTERS)
IMAGE_SHAPE = (28, 28, 1)


def _layers():
    from tensorflow.keras import layers

    return layers


# --- text -> text ---------------------------------------------------------


def build_text2text(units: int = 256):
    """LSTM encoder -> repeat -> LSTM decoder -> per-character softmax."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="text2text")
    # input_shape=(None, V) keeps the query length flexible.
    model.add(kl.LSTM(units, input_shape=(None, VOCABULARY_SIZE)))
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.LSTM(units, return_sequences=True))
    model.add(kl.TimeDistributed(kl.Dense(VOCABULARY_SIZE, activation="softmax")))

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


# --- image -> text --------------------------------------------------------


def build_image2text_lstm(units: int = 256):
    """Flatten each frame, encode the sequence with one LSTM."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="image2text_lstm")
    model.add(kl.TimeDistributed(kl.Flatten(), input_shape=(5, 28, 28, 1)))
    model.add(kl.LSTM(units, return_sequences=False))
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.LSTM(units, return_sequences=True))
    model.add(kl.TimeDistributed(kl.Dense(VOCABULARY_SIZE, activation="softmax")))

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_image2text_lstm_deep():
    """The flattened-pixel encoder, two layers deep on each side."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="image2text_lstm_deep")
    model.add(kl.TimeDistributed(kl.Flatten(), input_shape=(5, 28, 28, 1)))
    model.add(kl.LSTM(256, return_sequences=True))
    model.add(kl.LSTM(312, return_sequences=False))
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.LSTM(312, return_sequences=True))
    model.add(kl.LSTM(256, return_sequences=True))
    model.add(kl.TimeDistributed(kl.Dense(VOCABULARY_SIZE, activation="softmax")))

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_image2text_convlstm():
    """ConvLSTM encoder: keeps the 2D structure instead of flattening it."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="image2text_convlstm")
    model.add(
        kl.ConvLSTM2D(
            filters=64, kernel_size=(3, 3), return_sequences=False, input_shape=(5, 28, 28, 1)
        )
    )
    model.add(kl.GlobalAveragePooling2D())
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.LSTM(256, return_sequences=True))
    model.add(kl.TimeDistributed(kl.Dense(VOCABULARY_SIZE, activation="softmax")))

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_image2text_convlstm_deep():
    """Two ConvLSTM layers followed by a two-layer LSTM decoder."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="image2text_convlstm_deep")
    model.add(
        kl.ConvLSTM2D(
            filters=64, kernel_size=(3, 3), return_sequences=True, input_shape=(5, 28, 28, 1)
        )
    )
    model.add(kl.ConvLSTM2D(filters=32, kernel_size=(3, 3), return_sequences=False))
    model.add(kl.GlobalAveragePooling2D())
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.LSTM(256, return_sequences=True))
    model.add(kl.LSTM(312, return_sequences=True))
    model.add(kl.TimeDistributed(kl.Dense(VOCABULARY_SIZE, activation="softmax")))

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


# --- text -> image --------------------------------------------------------


def build_text2image_deconv():
    """Decode to a small feature map, then upsample with transposed convolutions."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="text2image_deconv")
    model.add(kl.LSTM(512, return_sequences=True, input_shape=(None, VOCABULARY_SIZE)))
    model.add(kl.LSTM(196, return_sequences=True))
    model.add(kl.LSTM(196, return_sequences=False))
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.TimeDistributed(kl.Reshape((14, 14, 1))))
    model.add(
        kl.TimeDistributed(
            kl.Conv2DTranspose(64, (3, 3), strides=(2, 2), padding="same", activation="sigmoid")
        )
    )
    model.add(
        kl.TimeDistributed(kl.Conv2DTranspose(32, (3, 3), padding="same", activation="sigmoid"))
    )
    model.add(
        kl.TimeDistributed(kl.Conv2DTranspose(1, (3, 3), padding="same", activation="sigmoid"))
    )

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_text2image_branched():
    """One independent decoder branch per output digit.

    Gives each of the three answer positions its own parameters instead of
    sharing a decoder across timesteps.
    """
    import tensorflow as tf

    kl = _layers()

    inputs = kl.Input(shape=(None, VOCABULARY_SIZE))
    x = kl.LSTM(512, return_sequences=True)(inputs)
    x = kl.LSTM(784, return_sequences=False)(x)

    def digit_branch(features, name: str):
        branch = kl.Dense(784, activation="relu")(features)
        branch = kl.Reshape((28, 28, 1))(branch)
        for filters in (128, 64, 64):
            branch = kl.Conv2DTranspose(filters, (3, 3), padding="same", activation="relu")(branch)
        return kl.Conv2DTranspose(1, (3, 3), padding="same", activation="sigmoid", name=name)(
            branch
        )

    outputs = [digit_branch(x, f"digit_{index + 1}") for index in range(MAX_ANSWER_LENGTH)]

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="text2image_branched")
    model.compile(
        loss=["binary_crossentropy"] * MAX_ANSWER_LENGTH,
        optimizer="adam",
        metrics=[["accuracy"]] * MAX_ANSWER_LENGTH,
    )
    return model


def build_text2image_vector():
    """Pure recurrent decoder: predict 784 pixels per step and reshape."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="text2image_vector")
    model.add(kl.LSTM(124, return_sequences=True, input_shape=(None, VOCABULARY_SIZE)))
    model.add(kl.LSTM(196, return_sequences=True))
    model.add(kl.LSTM(392, return_sequences=False))
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.LSTM(392, return_sequences=True))
    model.add(kl.LSTM(392, return_sequences=True))
    model.add(kl.LSTM(784, return_sequences=True))
    model.add(kl.TimeDistributed(kl.Dense(1568, activation="tanh")))
    model.add(kl.TimeDistributed(kl.Dense(784, activation="sigmoid")))
    model.add(kl.TimeDistributed(kl.Reshape((28, 28, 1))))

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_text2image_convlstm():
    """Reshape straight to image size, then refine with a ConvLSTM stack."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="text2image_convlstm")
    model.add(kl.LSTM(784, return_sequences=False, input_shape=(None, VOCABULARY_SIZE)))
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.TimeDistributed(kl.Reshape((28, 28, 1))))
    model.add(kl.ConvLSTM2D(64, (3, 3), return_sequences=True, padding="same"))
    model.add(kl.ConvLSTM2D(32, (3, 3), return_sequences=True, padding="same"))
    model.add(kl.ConvLSTM2D(1, (3, 3), return_sequences=True, padding="same"))

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_text2image_hybrid():
    """Transposed convolution for shape, one ConvLSTM layer for consistency."""
    import tensorflow as tf

    kl = _layers()
    model = tf.keras.Sequential(name="text2image_hybrid")
    model.add(kl.LSTM(512, return_sequences=True, input_shape=(None, VOCABULARY_SIZE)))
    model.add(kl.LSTM(784, return_sequences=False))
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.TimeDistributed(kl.Reshape((28, 28, 1))))
    model.add(
        kl.TimeDistributed(kl.Conv2DTranspose(1, (3, 3), padding="same", activation="sigmoid"))
    )
    model.add(kl.ConvLSTM2D(1, (3, 3), return_sequences=True, padding="same"))

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_text2image_two_part(text2text_model):
    """Reuse a trained text-to-text encoder, frozen, with a new image decoder.

    If the text model already learned to represent the answer, the decoder only
    has to learn to *draw* it -- which separates "can it compute?" from "can it
    render?".
    """
    import tensorflow as tf

    kl = _layers()

    encoder_layer = text2text_model.layers[0]
    encoder_layer.trainable = False

    model = tf.keras.Sequential(name="text2image_two_part")
    model.add(encoder_layer)
    model.add(kl.RepeatVector(MAX_ANSWER_LENGTH))
    model.add(kl.TimeDistributed(kl.Dense(784, activation="relu")))
    model.add(kl.TimeDistributed(kl.Reshape((28, 28, 1))))
    model.add(
        kl.TimeDistributed(kl.Conv2DTranspose(128, (3, 3), padding="same", activation="relu"))
    )
    model.add(
        kl.TimeDistributed(kl.Conv2DTranspose(64, (3, 3), padding="same", activation="relu"))
    )
    model.add(
        kl.TimeDistributed(kl.Conv2DTranspose(1, (3, 3), padding="same", activation="sigmoid"))
    )
    model.add(kl.ConvLSTM2D(1, (3, 3), return_sequences=True, padding="same"))

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


TEXT2TEXT_MODELS = {"lstm": build_text2text}

IMAGE2TEXT_MODELS = {
    "lstm": build_image2text_lstm,
    "lstm-deep": build_image2text_lstm_deep,
    "convlstm": build_image2text_convlstm,
    "convlstm-deep": build_image2text_convlstm_deep,
}

TEXT2IMAGE_MODELS = {
    "deconv": build_text2image_deconv,
    "branched": build_text2image_branched,
    "vector": build_text2image_vector,
    "convlstm": build_text2image_convlstm,
    "hybrid": build_text2image_hybrid,
}
