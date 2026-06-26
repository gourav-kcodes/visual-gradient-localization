# CNN From Scratch: A NumPy Deep Learning Engine + Grad-CAM Localization

[![tests](https://github.com/<your-username>/cnn-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/<your-username>/cnn-from-scratch/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A convolutional neural network framework built from scratch in NumPy --
no PyTorch, no TensorFlow, no autograd library anywhere in the core engine.
Every forward pass, every backward pass, and every gradient in this repo
is hand-derived and hand-implemented, and then proven correct against
numerical differentiation rather than just trusted to "look about right."

On top of the engine: a real training run on Fashion-MNIST (**90.41% test
accuracy**), and a from-scratch implementation of **Grad-CAM**, used here
for weakly-supervised object localization -- drawing bounding boxes around
the regions a prediction actually depended on, with no bounding-box labels
ever used in training.

## Why this project exists

Most "CNN from scratch" repos on GitHub stop at "it trains and the loss
goes down." That's a weak correctness signal -- a network with a subtly
wrong backward pass can often still learn *something*, just worse than it
should. This project is built around a stronger standard: every layer's
backward pass is checked against numerical (finite-difference) gradients
before it's trusted, the same way you'd verify a gradient implementation
in a research setting. Two real bugs were caught this way during
development (see [`docs/debugging_notes.md`](docs/debugging_notes.md)) --
neither would have been visible just by watching the loss curve.

## Results

Trained for 12 epochs on the real Fashion-MNIST dataset (55,000 train /
5,000 validation / 10,000 test images), using only the layers and
optimizer implemented in this repo (`Conv2D`, `MaxPool2D`, `Dense`,
`ReLU`, `Dropout`, `BatchNorm2D`, `Adam`).

| Metric | Value |
|---|---|
| Test accuracy | **90.41%** |
| Best validation accuracy | 91.22% (epoch 11) |
| Test loss (cross-entropy) | 0.2591 |
| Parameters | ~102K |
| Training time | ~50s/epoch on CPU (im2col-vectorized, no GPU) |

![Training curves](results/training_curves.png)

![Confusion matrix](results/confusion_matrix.png)

Per-class accuracy follows the pattern you'd expect for Fashion-MNIST:
upper-body garments (Shirt, Pullover, Coat, T-shirt) are mutually
confusable (75-85% each), while structurally distinct classes (Trouser,
Bag, Sneaker, Sandal, Ankle boot) are all >95%. This is the same confusion
pattern reported across the broader Fashion-MNIST benchmark literature,
which is a good sanity check that the model learned real visual structure
rather than some dataset artifact.

## Correctness verification

The core claim of a "from scratch" project is that the math is actually
right, not just that training converges. This is checked two ways:

1. **Per-layer gradient checking** (`tests/test_gradients.py`): for every
   layer (`Conv2D` with and without padding/stride, `MaxPool2D`, `Dense`,
   `ReLU`, `BatchNorm2D`), the analytical gradient from `backward()` is
   compared against a numerical finite-difference gradient. All checks
   pass at relative error <1e-5.
2. **End-to-end integration check** (`tests/test_model.py`): the same
   check, but for a full multi-layer model plus the softmax
   cross-entropy loss, proving the *composition* of layers is correct,
   not just each one in isolation.

```bash
python -m pytest tests/ -v
# 10 passed
```

Full derivation of the trickiest backward pass (im2col-based Conv2D) is in
[`docs/math_derivation.md`](docs/math_derivation.md).

## Grad-CAM localization

[Grad-CAM](https://arxiv.org/abs/1610.02391) needs the gradient of a class
score with respect to a convolutional feature map. Since this project's
`backward()` already computes exact gradients, Grad-CAM falls out as a
~50-line module (`numpy_cnn/gradcam.py`) that runs backward only through
the layers *after* the target feature map -- no extra framework needed.

Thresholding the resulting heatmap gives a bounding box: a
**weakly-supervised localization** result, despite the model never seeing
a single bounding-box label during training.

![Grad-CAM localization](results/gradcam_localization.png)

The heatmaps and boxes consistently land on the class-discriminative
region rather than the whole garment -- bag *handles*, the gap between
trouser *legs*, dress *hems*, boot *openings*. This is also where the
project's most interesting honest finding came from: a deeper conv layer
gives measurably more border-biased heatmaps than the shallow layer used
here, likely from zero-padding boundary effects. Full discussion in
[`docs/gradcam_notes.md`](docs/gradcam_notes.md).

## How it works

```
Input (1x28x28)
  -> Conv2D(1->8, 3x3, pad=1) -> ReLU -> MaxPool(2x2)      # 28x28 -> 14x14
  -> Conv2D(8->16, 3x3, pad=1) -> ReLU -> MaxPool(2x2)     # 14x14 -> 7x7
  -> Flatten -> Dense(784->128) -> ReLU -> Dropout(0.3)
  -> Dense(128->10) -> Softmax Cross-Entropy
```

`Conv2D` and `MaxPool2D` are implemented via the **im2col** trick: instead
of four nested Python loops per convolution, the sliding-window patches
are rearranged into columns so the whole operation becomes one matrix
multiply (and its transpose, for the backward pass). This is what makes
training on the full 55,000-image training set in pure NumPy take ~50
seconds per epoch instead of tens of minutes.

## Repo structure

```
numpy_cnn/           Core engine: layers, losses, optimizers, model, Grad-CAM
  layers.py            Conv2D, MaxPool2D, Dense, ReLU, Dropout, BatchNorm2D
  optimizers.py        SGD (momentum), Adam
  model.py             Sequential model wrapper
  losses.py            Softmax cross-entropy
  gradcam.py           Grad-CAM + bounding-box extraction
  utils.py             im2col / col2im, minibatch iteration
  data.py              Fashion-MNIST IDX file loader

tests/               Gradient-check + integration test suite
scripts/             Training, plotting, Grad-CAM visualization, data download
docs/                Math derivations, debugging notes, Grad-CAM analysis
results/             Trained weights, metrics, generated figures
```

## Getting started

```bash
git clone https://github.com/<your-username>/cnn-from-scratch.git
cd cnn-from-scratch
pip install -r requirements.txt

python -m pytest tests/ -v              # verify correctness first
python scripts/download_data.py         # fetch Fashion-MNIST
python scripts/train_fashion_mnist.py --epochs 12   # ~10 min on CPU; resumable, see below
python scripts/make_plots.py
python scripts/gradcam_visualization.py
```

Training is checkpoint/resumable -- if interrupted (or run in short bursts
on a time-limited environment like a free Colab/Kaggle session), simply
re-running `train_fashion_mnist.py` with the same `--epochs` picks up
exactly where it left off (`--max_seconds` caps a single run's wall time
if you need to budget it explicitly).

## Limitations

Stated honestly, not hidden:

- **No GPU acceleration.** Pure NumPy means everything is CPU-bound; this
  doesn't scale to ImageNet-sized images or deep ResNet-style
  architectures in reasonable time.
- **im2col memory overhead.** The im2col transform trades memory for
  speed -- it materializes overlapping patches explicitly, so memory use
  grows with kernel size and image resolution faster than a true
  convolution implementation would need.
- **Grad-CAM border effect at deeper layers.** Documented in
  [`docs/gradcam_notes.md`](docs/gradcam_notes.md) -- the deeper conv
  layer's heatmaps are measurably more biased toward image corners,
  likely a zero-padding boundary artifact rather than a code bug (verified
  via gradient checks), but a real limitation of this architecture
  nonetheless.
- **No data augmentation.** Train/val accuracy gap (train loss 0.21 vs.
  val loss 0.25 by epoch 12) suggests mild overfitting that augmentation
  (random crops, flips) would likely reduce further.
- **Single dataset.** Only validated on Fashion-MNIST (28x28 grayscale);
  no claim is made about how the engine performs on larger or RGB images
  beyond what's architecturally obvious (it would work, just slower).

## Future work

- Data augmentation (random crop/flip) to close the train/val gap
- A from-scratch implementation of a simple anchor-based detection head,
  using the existing Conv2D/backward infrastructure, trained on a
  synthetic multi-object dataset
- GPU backend swap (e.g. via CuPy as a drop-in NumPy replacement) to
  benchmark the speedup from vectorized im2col on larger images

## References

- LeCun et al., 1998 -- gradient-based learning applied to document
  recognition (the original CNN backprop formulation)
- Selvaraju et al., 2017 -- Grad-CAM: visual explanations from deep
  networks via gradient-based localization
- Xiao et al., 2017 -- Fashion-MNIST: a novel image dataset for
  benchmarking machine learning algorithms
- Ioffe & Szegedy, 2015 -- batch normalization

## License

MIT -- see [`LICENSE`](LICENSE).
