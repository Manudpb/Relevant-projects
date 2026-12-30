"""Convolutional autoencoder, variational autoencoder and GAN.

The three share the same encoder/decoder blocks but need very different
hyperparameters, which is one of the findings of this project:

===========  ==========  =======  ===========================================
model        latent dim  filters  why
===========  ==========  =======  ===========================================
CAE          512         128      reconstruction wants a wide bottleneck
VAE          4           32       a wide latent space with a KL term collapses
GAN          150         350      the generator needs capacity to fool a critic
===========  ==========  =======  ===========================================

Carrying the autoencoder's settings over to the VAE produces grey images, and
carrying the VAE's settings over to the GAN produces noise. Each is included
below as a "bad configuration" alongside the working one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .networks import build_conv_net, build_deconv_net

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Hyperparameters:
    """One configuration of a generative model."""

    latent_dim: int
    filters: int
    n_layers: int = 2
    label: str = ""


#: The configurations compared in the report.
CONFIGURATIONS = {
    "cae": Hyperparameters(512, 128, 2, "autoencoder (reconstruction)"),
    "vae-bad": Hyperparameters(512, 128, 2, "VAE with the autoencoder's settings"),
    "vae-good": Hyperparameters(4, 32, 2, "VAE, small latent space and few filters"),
    "gan-bad": Hyperparameters(4, 32, 2, "GAN with the VAE's settings"),
    "gan-good": Hyperparameters(150, 350, 2, "GAN, wide latent space and many filters"),
}


# --- Convolutional autoencoder -------------------------------------------


def build_autoencoder(data_shape, latent_dim: int, filters: int = 128, n_layers: int = 2):
    """Encoder + decoder trained end to end on pixel reconstruction."""
    import tensorflow as tf

    encoder = build_conv_net(
        in_shape=data_shape, out_shape=latent_dim, filters=filters, n_downsampling_layers=n_layers
    )
    decoder = build_deconv_net(
        latent_dim,
        activation_out="sigmoid",
        filters=filters,
        n_upsampling_layers=n_layers,
        image_size=data_shape[0],
    )

    autoencoder = tf.keras.Sequential([encoder, decoder], name="convolutional_autoencoder")
    # Pixel-wise binary cross-entropy against the input itself.
    autoencoder.compile(loss="binary_crossentropy", optimizer="adam")
    return autoencoder


# --- Variational autoencoder ---------------------------------------------


def _sampling_layer():
    """The reparameterisation trick as a Keras layer."""
    import tensorflow as tf

    class Sampling(tf.keras.layers.Layer):
        """Sample ``z = mean + exp(0.5 * log_var) * epsilon``.

        Sampling this way keeps the randomness in ``epsilon``, so gradients
        still flow through ``mean`` and ``log_var``.
        """

        def call(self, inputs):
            z_mean, z_log_var = inputs
            batch = tf.shape(z_mean)[0]
            dim = tf.shape(z_mean)[1]
            epsilon = tf.random.normal(shape=(batch, dim))
            return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    return Sampling


def build_vae(data_shape, latent_dim: int, filters: int = 32, n_layers: int = 2):
    """Return ``(encoder, decoder, vae)`` with the KL term already attached."""
    import tensorflow as tf
    from tensorflow.keras.layers import Dense

    Sampling = _sampling_layer()

    # The encoder outputs twice the latent width: means and log-variances.
    backbone = build_conv_net(
        data_shape, latent_dim * 2, filters=filters, n_downsampling_layers=n_layers
    )
    z_mean = Dense(latent_dim, name="z_mean")(backbone.output)
    z_log_var = Dense(latent_dim, name="z_log_var")(backbone.output)
    z = Sampling()([z_mean, z_log_var])

    encoder = tf.keras.Model(inputs=backbone.input, outputs=z, name="vae_encoder")
    decoder = build_deconv_net(
        latent_dim,
        activation_out="sigmoid",
        filters=filters,
        n_upsampling_layers=n_layers,
        image_size=data_shape[0],
    )
    vae = tf.keras.Model(inputs=encoder.input, outputs=decoder(z), name="vae")

    class KLLossLayer(tf.keras.layers.Layer):
        """Adds the KL divergence from N(0, 1), normalised per pixel."""

        def call(self, inputs):
            mean, log_var = inputs
            kl_loss = -0.5 * tf.reduce_sum(log_var - tf.square(mean) - tf.exp(log_var) + 1)
            self.add_loss(kl_loss / tf.cast(np.prod(data_shape), tf.float32))
            return inputs

    KLLossLayer()([z_mean, z_log_var])

    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="binary_crossentropy")
    return encoder, decoder, vae


# --- GAN ------------------------------------------------------------------


def build_gan(
    data_shape,
    latent_dim: int,
    filters: int = 350,
    learning_rate: float = 2e-4,
    beta_1: float = 0.5,
    n_layers: int = 2,
):
    """Return ``(discriminator, generator, gan)``.

    The generator ends in ``tanh``, so it must be trained on data scaled to
    [-1, 1]. ``discriminator.trainable = False`` is set *after* the
    discriminator is compiled, so it keeps training on its own batches while
    staying frozen inside the combined model.
    """
    import tensorflow as tf
    from tensorflow.keras.optimizers import Adam

    optimizer = Adam(learning_rate=learning_rate, beta_1=beta_1)

    generator = build_deconv_net(
        latent_dim,
        activation_out="tanh",
        filters=filters,
        n_upsampling_layers=n_layers,
        image_size=data_shape[0],
    )
    discriminator = build_conv_net(
        in_shape=data_shape, out_shape=1, filters=filters, n_downsampling_layers=n_layers
    )
    discriminator.compile(loss="binary_crossentropy", optimizer=optimizer)

    discriminator.trainable = False
    gan = tf.keras.Model(
        inputs=generator.input, outputs=discriminator(generator.output), name="gan"
    )
    gan.compile(loss="binary_crossentropy", optimizer=optimizer)
    return discriminator, generator, gan
