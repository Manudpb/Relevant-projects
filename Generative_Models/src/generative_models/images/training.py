"""Training loops and visualisation for the image generators.

Two details that the original notebook got wrong and that are fixed here:

* **Sample the latent space once, before training.** Drawing fresh noise every
  epoch means a changing picture could be the model improving *or* a different
  sample; a fixed noise vector makes epoch-to-epoch progress legible.
* **Rescale GAN output before plotting.** The generator emits [-1, 1] but
  matplotlib expects [0, 1], so unrescaled images get silently clipped into
  nonsense.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Figures are written to disk, not shown.
import matplotlib.pyplot as plt  # noqa: E402

from .dataset import rescale_to_unit  # noqa: E402

logger = logging.getLogger(__name__)


def grid_plot(
    images: np.ndarray,
    output_path: str | Path,
    title: str = "",
    n: int = 3,
    scale: bool = False,
) -> Path:
    """Save an ``n x n`` grid of images; ``scale=True`` for [-1, 1] input."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if scale:
        images = rescale_to_unit(images)

    figure = plt.figure(figsize=(2 * n, 2 * n))
    for index in range(min(n * n, len(images))):
        plt.subplot(n, n, 1 + index)
        plt.axis("off")
        plt.imshow(np.clip(images[index], 0, 1))
    figure.suptitle(title, fontsize=14)
    figure.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(figure)
    return output_path


def train_autoencoder(
    autoencoder,
    dataset: np.ndarray,
    epochs: int = 50,
    batch_size: int = 64,
    output_dir: str | Path = "outputs",
) -> None:
    """Train the autoencoder, saving original/reconstruction grids per epoch."""
    output_dir = Path(output_dir)
    samples = dataset[:9]

    for epoch in range(epochs):
        # X = y: the target of an autoencoder is its own input.
        autoencoder.fit(x=dataset, y=dataset, epochs=1, batch_size=batch_size, verbose=2)

        reconstructed = autoencoder.predict(samples, verbose=0)
        grid_plot(samples, output_dir / f"cae_original_{epoch:03d}.png", title="Original")
        grid_plot(
            reconstructed,
            output_dir / f"cae_reconstructed_{epoch:03d}.png",
            title=f"Reconstructed (epoch {epoch})",
        )


def train_vae(
    vae,
    decoder,
    dataset: np.ndarray,
    latent_dim: int,
    epochs: int = 20,
    batch_size: int = 64,
    coefficient: float = 6.0,
    seed: int = 123,
    output_dir: str | Path = "outputs",
) -> None:
    """Train the VAE, decoding the *same* latent vectors after every epoch.

    ``coefficient`` shrinks the sampled vectors: the decoder is sharpest near
    the centre of the prior, so dividing by ~6 samples from a tighter region
    than the unit Gaussian.
    """
    output_dir = Path(output_dir)
    rng = np.random.RandomState(seed)
    latent_vectors = rng.randn(9, latent_dim)

    for epoch in range(epochs):
        vae.fit(x=dataset, y=dataset, epochs=1, batch_size=batch_size, verbose=2)

        images = decoder(latent_vectors / coefficient)
        grid_plot(
            np.asarray(images),
            output_dir / f"vae_samples_{epoch:03d}.png",
            title=f"VAE samples (epoch {epoch})",
        )


def train_gan(
    generator,
    discriminator,
    gan,
    dataset: np.ndarray,
    latent_dim: int,
    epochs: int = 20,
    batch_size: int = 64,
    output_dir: str | Path = "outputs",
) -> None:
    """Alternate discriminator and generator updates for ``epochs`` passes."""
    import tensorflow as tf
    from tqdm import tqdm

    output_dir = Path(output_dir)
    batches_per_epoch = dataset.shape[0] // batch_size
    fixed_noise = tf.random.normal(shape=(9, latent_dim))

    for epoch in range(epochs):
        for _ in tqdm(range(batches_per_epoch), desc=f"epoch {epoch + 1}/{epochs}"):
            # --- discriminator: half real, half generated ---
            half = batch_size // 2
            latent_vectors = tf.random.normal(shape=(half, latent_dim))
            fake_data = generator(latent_vectors, training=False)
            real_data = dataset[np.random.randint(0, dataset.shape[0], half)]

            x = tf.concat([real_data, fake_data], axis=0)
            y = tf.concat([tf.ones((half, 1)), tf.zeros((half, 1))], axis=0)
            discriminator.train_on_batch(x, y)

            # --- generator: ask the frozen discriminator to call fakes real ---
            latent_vectors = tf.random.normal(shape=(batch_size, latent_dim))
            gan.train_on_batch(latent_vectors, tf.ones((batch_size, 1)))

        generated = generator(fixed_noise, training=False).numpy()
        grid_plot(
            generated,
            output_dir / f"gan_samples_{epoch:03d}.png",
            title=f"GAN samples (epoch {epoch})",
            scale=True,
        )


def interpolate_latent(
    decoder,
    latent_dim: int,
    output_path: str | Path,
    steps: int = 5,
    coefficient: float = 1.0,
    scale: bool = False,
    seeds: tuple[int, int] = (100, 11),
) -> Path:
    """Walk a straight line between two latent points and decode each step.

    A smooth sequence means the latent space is continuous rather than a set of
    memorised points -- the property that separates a generative model from a
    lookup table.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start = np.random.RandomState(seeds[0]).randn(1, latent_dim)
    end = np.random.RandomState(seeds[1]).randn(1, latent_dim)
    alphas = np.linspace(0, 1, steps)
    points = np.vstack([start + alpha * (end - start) for alpha in alphas])

    images = np.asarray(decoder(points / coefficient))
    if scale:
        images = rescale_to_unit(images)

    labels = ["x", *[f"x+{alpha:.2f}(y-x)" for alpha in alphas[1:-1]], "y"]
    figure = plt.figure(figsize=(3 * steps, 3))
    for index in range(steps):
        plt.subplot(1, steps, 1 + index)
        plt.axis("off")
        plt.imshow(np.clip(images[index], 0, 1))
        plt.title(labels[index], fontsize=12)
    figure.suptitle(f"Latent interpolation ({steps} steps)", fontsize=14)
    figure.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(figure)
    return output_path
