"""The dog-face dataset used for the generative models.

The images come from the Kaggle "animal faces" (AFHQ) dataset; only the dog
split is used. They are resized to 96x96x3 -- slightly larger than the 64x64 of
the reference notebook, so more detail survives, while still training in
reasonable time.

Scaling matters here and is not cosmetic: a decoder with a ``sigmoid`` output
needs targets in [0, 1], while a GAN generator with ``tanh`` output needs
[-1, 1]. Loading with the wrong range is the quiet way to get grey mush.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "andrewmvd/animal-faces"
IMAGE_SIZE = 96


def download_dog_faces(destination: str | Path = "my_data") -> Path:
    """Download AFHQ from Kaggle and collect the dog images into one folder."""
    import kagglehub

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    root = Path(kagglehub.dataset_download(KAGGLE_DATASET)) / "afhq"
    logger.info("Dataset downloaded to %s", root)

    moved = 0
    for split in ("train", "val"):
        folder = root / split / "dog"
        if not folder.exists():
            logger.warning("Missing %s", folder)
            continue
        for path in folder.glob("*.jpg"):
            shutil.move(str(path), destination / path.name)
            moved += 1

    logger.info("Collected %d dog images into %s", moved, destination)
    return destination


def images_to_npy(
    image_folder: str | Path,
    output_file: str | Path = "my_images.npy",
    image_size: int = IMAGE_SIZE,
) -> Path:
    """Resize every JPEG in ``image_folder`` and stack them into one ``.npy``."""
    from PIL import Image

    image_folder, output_file = Path(image_folder), Path(output_file)
    paths = sorted(image_folder.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No .jpg files in {image_folder}")

    data = np.zeros((len(paths), image_size, image_size, 3), dtype=np.uint8)
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            data[index] = np.array(image.resize((image_size, image_size)))

    np.save(output_file, data)
    logger.info("Wrote %s with shape %s", output_file, data.shape)
    return output_file


def load_real_samples(path: str | Path = "my_images.npy", scale: bool = False) -> np.ndarray:
    """Load the image array, scaled to [-1, 1] (``scale=True``) or [0, 1]."""
    data = np.load(Path(path), fix_imports=True, encoding="latin1")
    return (data - 127.5) / 127.5 if scale else data / 255.0


def rescale_to_unit(images: np.ndarray) -> np.ndarray:
    """Map [-1, 1] images back to [0, 1] so they can be displayed."""
    return (images + 1) / 2
