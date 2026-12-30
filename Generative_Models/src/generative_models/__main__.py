"""Command-line interface for both halves of the project.

Examples::

    # Part 1: generative models on dog faces
    python -m generative_models prepare-images --destination ../data/dogs
    python -m generative_models cae --epochs 50
    python -m generative_models vae --config vae-good --interpolate
    python -m generative_models gan --config gan-good --interpolate

    # Part 2: sequence-to-sequence arithmetic
    python -m generative_models text2text --test-size 0.9
    python -m generative_models image2text --model convlstm-deep
    python -m generative_models text2image --model branched
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    from .arithmetic.models import IMAGE2TEXT_MODELS, TEXT2IMAGE_MODELS
    from .images.models import CONFIGURATIONS

    parser = argparse.ArgumentParser(
        prog="generative_models",
        description="Generative models on dog faces, and seq2seq arithmetic with RNNs.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--log-level", default="INFO")

    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-images", help="Download and prepare the dog faces.")
    prepare.add_argument("--destination", type=Path, default=Path("my_data"))
    prepare.add_argument("--npy", type=Path, default=Path("my_images.npy"))

    for name, help_text in (
        ("cae", "Convolutional autoencoder."),
        ("vae", "Variational autoencoder."),
        ("gan", "Generative adversarial network."),
    ):
        image_parser = subparsers.add_parser(name, help=help_text)
        image_parser.add_argument("--images", type=Path, default=Path("my_images.npy"))
        image_parser.add_argument(
            "--config",
            choices=sorted(CONFIGURATIONS),
            help="Named hyperparameter configuration (see the README table).",
        )
        image_parser.add_argument("--epochs", type=int)
        image_parser.add_argument("--batch-size", type=int, default=64)
        if name != "cae":
            image_parser.add_argument(
                "--interpolate",
                action="store_true",
                help="Also walk the latent space between two random points.",
            )

    text2text = subparsers.add_parser("text2text", help="Text query -> text answer.")
    text2text.add_argument("--test-size", type=float, default=0.9)
    text2text.add_argument("--epochs", type=int, default=30)

    image2text = subparsers.add_parser("image2text", help="Image query -> text answer.")
    image2text.add_argument("--model", choices=sorted(IMAGE2TEXT_MODELS), default="lstm-deep")
    image2text.add_argument("--test-size", type=float, default=0.9)
    image2text.add_argument("--epochs", type=int, default=30)

    text2image = subparsers.add_parser("text2image", help="Text query -> image answer.")
    text2image.add_argument("--model", choices=sorted(TEXT2IMAGE_MODELS), default="deconv")
    text2image.add_argument("--test-size", type=float, default=0.5)
    text2image.add_argument("--epochs", type=int, default=30)

    return parser


def _run_images(args) -> int:
    from .images.dataset import load_real_samples
    from .images.models import CONFIGURATIONS, build_autoencoder, build_gan, build_vae
    from .images.training import interpolate_latent, train_autoencoder, train_gan, train_vae

    defaults = {"cae": "cae", "vae": "vae-good", "gan": "gan-good"}
    config = CONFIGURATIONS[args.config or defaults[args.command]]
    logger.info("Configuration: %s", config)

    # A GAN generator ends in tanh, so it needs data in [-1, 1].
    dataset = load_real_samples(args.images, scale=args.command == "gan")
    data_shape = dataset.shape[1:]

    if args.command == "cae":
        model = build_autoencoder(data_shape, config.latent_dim, config.filters, config.n_layers)
        train_autoencoder(
            model,
            dataset,
            epochs=args.epochs or 50,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
        )
        return 0

    if args.command == "vae":
        _, decoder, vae = build_vae(
            data_shape, config.latent_dim, config.filters, config.n_layers
        )
        train_vae(
            vae,
            decoder,
            dataset,
            config.latent_dim,
            epochs=args.epochs or 20,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
        )
        if args.interpolate:
            path = interpolate_latent(
                decoder,
                config.latent_dim,
                args.output_dir / "vae_interpolation.png",
                coefficient=3.0,
            )
            print(f"wrote {path}")
        return 0

    discriminator, generator, gan = build_gan(
        data_shape, config.latent_dim, config.filters, n_layers=config.n_layers
    )
    train_gan(
        generator,
        discriminator,
        gan,
        dataset,
        config.latent_dim,
        epochs=args.epochs or 20,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )
    if args.interpolate:
        path = interpolate_latent(
            generator,
            config.latent_dim,
            args.output_dir / "gan_interpolation.png",
            scale=True,
            seeds=(102, 103),
        )
        print(f"wrote {path}")
    return 0


def _run_arithmetic(args) -> int:
    import numpy as np

    from .arithmetic.analysis import (
        mistakes_by_operation,
        operation_distribution,
        plot_distribution,
        plot_error_rates,
    )
    from .arithmetic.dataset import create_data, encode_labels
    from .arithmetic.models import (
        IMAGE2TEXT_MODELS,
        TEXT2IMAGE_MODELS,
        build_text2text,
    )
    from .arithmetic.training import (
        make_splits,
        plot_generated_answers,
        train_image_decoder,
        train_sequence_model,
    )

    queries, query_images, answers, answer_images = create_data()

    if args.command == "text2image":
        splits = make_splits(
            encode_labels(queries), answer_images[..., np.newaxis], queries, args.test_size
        )
        branched = args.model == "branched"
        model = TEXT2IMAGE_MODELS[args.model]()
        train_image_decoder(model, splits, epochs=args.epochs, branched=branched)
        path = plot_generated_answers(
            model,
            splits,
            args.output_dir / f"text2image_{args.model}.png",
            branched=branched,
        )
        print(f"wrote {path}")
        return 0

    if args.command == "text2text":
        inputs = encode_labels(queries)
        model = build_text2text()
    else:
        inputs = query_images[..., np.newaxis]
        model = IMAGE2TEXT_MODELS[args.model]()

    splits = make_splits(inputs, encode_labels(answers), queries, args.test_size)
    result = train_sequence_model(model, splits, epochs=args.epochs)

    predictions = model.predict(splits.x_test, verbose=0)
    mistakes, totals = mistakes_by_operation(splits.queries_test, predictions, splits.y_test)

    plot_distribution(
        operation_distribution(splits.queries_train),
        args.output_dir / f"{args.command}_train_distribution.png",
        title="Training set composition by operation type",
    )
    plot_error_rates(
        mistakes,
        totals,
        args.output_dir / f"{args.command}_errors.png",
        title=f"{result.name}: error rate by operation type",
    )

    print(f"\n{result}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "prepare-images":
        from .images.dataset import download_dog_faces, images_to_npy

        folder = download_dog_faces(args.destination)
        path = images_to_npy(folder, args.npy)
        print(f"wrote {path}")
        return 0

    if args.command in ("cae", "vae", "gan"):
        return _run_images(args)

    return _run_arithmetic(args)


if __name__ == "__main__":
    raise SystemExit(main())
