"""Shared convolutional encoder / deconvolutional decoder.

Every model in part 1 -- autoencoder, VAE and GAN -- is assembled from these two
building blocks. Both use stride-2 3x3 convolutions, so each layer halves (or
doubles) the spatial resolution; the decoder computes its starting resolution
from the number of upsampling layers so that the output always matches the input
image size.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

CONV_ARGS: dict = {
    "kernel_size": (3, 3),
    "strides": (2, 2),
    "padding": "same",
    "activation": "relu",
}


def build_conv_net(
    in_shape,
    out_shape: int,
    n_downsampling_layers: int = 2,
    filters: int = 128,
    out_activation: str = "sigmoid",
    summary: bool = False,
):
    """Downsampling encoder: image -> ``out_shape`` vector."""
    import tensorflow as tf
    from tensorflow.keras.layers import Conv2D, Dense, Flatten

    inputs = tf.keras.Input(shape=in_shape)
    x = Conv2D(filters=filters, name="enc_input", **CONV_ARGS)(inputs)
    for _ in range(n_downsampling_layers):
        x = Conv2D(filters=filters, **CONV_ARGS)(x)

    x = Flatten()(x)
    x = Dense(out_shape, activation=out_activation, name="enc_output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=x, name="Encoder")
    if summary:
        model.summary()
    return model


def build_deconv_net(
    latent_dim: int,
    n_upsampling_layers: int = 2,
    filters: int = 128,
    activation_out: str = "sigmoid",
    image_size: int = 96,
    summary: bool = False,
):
    """Upsampling decoder: latent vector -> ``image_size`` RGB image.

    The dense layer projects into the spatial resolution the upsampling stack
    needs (``image_size / 2**n_upsampling_layers``), which keeps the decoder's
    output aligned with the encoder's input for any depth.
    """
    import tensorflow as tf
    from tensorflow.keras.layers import Conv2D, Conv2DTranspose, Dense, Reshape

    start_size = int(image_size / 2**n_upsampling_layers)

    inputs = tf.keras.Input(shape=(latent_dim,))
    x = Dense(start_size * start_size * image_size, name="dec_input")(inputs)
    x = Reshape((start_size, start_size, image_size))(x)

    for _ in range(n_upsampling_layers):
        x = Conv2DTranspose(filters=filters, **CONV_ARGS)(x)

    # Final 3-channel projection back to an RGB image.
    x = Conv2D(
        filters=3,
        kernel_size=(3, 3),
        padding="same",
        activation=activation_out,
        name="dec_output",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=x, name="Decoder")
    if summary:
        model.summary()
    return model
