# Generative Models and Sequence-to-Sequence Arithmetic

A two-part project.

**Part 1 — image generation.** Convolutional autoencoders, variational
autoencoders and GANs trained to generate novel dog faces, comparing
reconstruction quality, latent-space behaviour, and why models that look alike
on paper need completely different hyperparameters.

**Part 2 — RNNs that do arithmetic.** Encoder-decoder networks that add and
subtract two-digit integers across three modalities — text→text, image→text and
text→image — with six distinct designs for the image-generation case, and an
error analysis that asks whether the networks are computing or memorising.

Full write-up: [`docs/Generative-Models-report.pdf`](docs/Generative-Models-report.pdf).

## Part 1: the same blocks, very different hyperparameters

All three models are assembled from one convolutional encoder and one
deconvolutional decoder. What changes is the configuration — and the differences
are not small:

| Model | Latent dim | Filters | Outcome |
| --- | --- | --- | --- |
| Convolutional autoencoder | 512 | 128 | Sharp reconstructions |
| VAE with the autoencoder's settings | 512 | 128 | **Grey mush** |
| VAE, tuned | **4** | **32** | Recognisable generated faces |
| GAN with the VAE's settings | 4 | 32 | **Noise** |
| GAN, tuned | **150** | **350** | Ears, eyes and noses visible (still grainy) |

Both failure modes are in the code as named configurations (`vae-bad`,
`gan-bad`), because the contrast is the point:

- **A VAE is not an autoencoder with extra loss.** Its objective adds a KL term
  pulling the latent distribution towards N(0,1). With a 512-dimensional latent
  space, that term dominates and the decoder collapses to the dataset mean —
  grey images. Shrinking the latent space to 4 dimensions with 32 filters makes
  the reconstruction and regularisation terms comparable again.
- **A GAN wants the opposite.** There is no KL term to balance; the generator
  needs enough capacity to beat a critic, so it wants a *wide* latent space and
  many channels.
- **Scaling is load-bearing.** Sigmoid decoders need data in [0, 1]; a `tanh`
  GAN generator needs [-1, 1] and its output must be rescaled before display, or
  matplotlib silently clips it into nonsense.

**Latent interpolation** walks a straight line between two latent points and
decodes each step. A smooth sequence is evidence the model learned a continuous
space rather than memorising points — both the VAE and GAN produce one, though
the VAE's is smoother and its samples are less diverse, as the variational
approximation predicts.

## Part 2: does an LSTM learn arithmetic?

20,000 queries covering every pair of integers 0–99 under `+` and `-`, in two
modalities simultaneously: a 5-character string, and a stack of five 28×28
images (MNIST digits plus hand-drawn operator glyphs with randomised endpoints).

| Task | Best model | Accuracy |
| --- | --- | --- |
| text → text | single-layer LSTM encoder/decoder | **98%** |
| image → text | multi-layer LSTM | **77%** (~24% better than single-layer) |
| text → image | "vector" LSTM decoder | best of six, judged by legibility + correctness |

**The finding: they memorise rather than compute.** Three separate pieces of
evidence point the same way:

1. **Errors track representation, not difficulty.** Queries are classified by
   operator, operand digit counts and carry/borrow. Mistakes concentrate in the
   operation types that are *underrepresented in the training split*, not in the
   ones that are intrinsically hardest. With a 90% test split only 2,000
   training examples remain, and whole categories (e.g. 1-digit + 1-digit, down
   to 8 examples in the smallest split) effectively vanish.
2. **Capacity, not understanding, drives improvement.** Going multi-layer on the
   image→text encoder adds ~24 accuracy points. If the model had learned
   addition, depth would not buy that much.
3. **The text→image comparison is instructive.** Of six designs, the purely
   recurrent "vector" decoder — the simplest, with no convolutions at all —
   produced the sharpest digits *and* the most valid answers. Transposed
   convolutions without sequential structure produced averaged, unreadable
   digits because the three output positions could not influence each other;
   the ConvLSTM decoder produced clean images that were arithmetically wrong.

The six text→image designs:

| Name | Decoder |
| --- | --- |
| `vector` | pure LSTM stack predicting 784 pixels per step — **best** |
| `branched` | an independent Conv2DTranspose branch per output digit |
| `convlstm` | reshape to image size, refine with ConvLSTM layers |
| `deconv` | transposed convolutions from a 14×14 feature map |
| `hybrid` | transposed convolution plus one ConvLSTM layer |
| two-part | frozen text→text encoder + a newly trained image decoder |

## Layout

```
Generative_Models/
├── README.md
├── requirements.txt
├── docs/
│   └── Generative-Models-report.pdf
└── src/generative_models/
    ├── images/                 # Part 1
    │   ├── dataset.py          # Kaggle download, resize to .npy, [0,1] vs [-1,1] scaling
    │   ├── networks.py         # shared conv encoder / deconv decoder
    │   ├── models.py           # autoencoder, VAE (sampling + KL), GAN; named configs
    │   └── training.py         # training loops, image grids, latent interpolation
    ├── arithmetic/             # Part 2
    │   ├── dataset.py          # query generation in both modalities, one-hot coding
    │   ├── models.py           # text2text, 4 image2text and 5 text2image designs
    │   ├── training.py         # splits, fit/score, generated-answer plots
    │   └── analysis.py         # operation classification, per-type error rates
    └── __main__.py             # command-line interface
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dog-face images come from the Kaggle
[animal faces (AFHQ)](https://www.kaggle.com/datasets/andrewmvd/animal-faces)
dataset and are downloaded on demand (`kagglehub` needs Kaggle credentials).
MNIST is fetched through Keras.

## Usage

```bash
cd src

# Part 1
python -m generative_models prepare-images --destination ../data/dogs --npy ../data/dogs.npy
python -m generative_models cae --images ../data/dogs.npy --epochs 50
python -m generative_models vae --images ../data/dogs.npy --config vae-good --interpolate
python -m generative_models vae --images ../data/dogs.npy --config vae-bad     # the grey-image failure
python -m generative_models gan --images ../data/dogs.npy --config gan-good --interpolate

# Part 2
python -m generative_models text2text  --test-size 0.9
python -m generative_models image2text --model lstm-deep
python -m generative_models image2text --model convlstm-deep
python -m generative_models text2image --model vector
```

Every run writes its figures to `outputs/`: sample grids per epoch, latent
interpolations, generated answer images, and — for the sequence tasks — the
training-set composition and error rate per operation type, which is where the
memorisation argument is actually visible.

**Runtime:** the autoencoder takes ~27 minutes for 50 epochs, and the GAN needs
around 10 epochs before anything dog-like appears.
