# Grad-CAM notes: shallow vs. deep layer, and a border-activation effect

Grad-CAM (Selvaraju et al., 2017) needs a target convolutional feature map
to weight by class-discriminative gradients. This model has two candidate
conv blocks, and they give visibly different heatmaps.

## What we tried

| Target layer | Resolution | Behavior |
|---|---|---|
| ReLU after **first** Conv2D | 28x28 (input resolution, no upsampling needed) | Heatmaps track object parts (bag handles, trouser leg-gaps, dress hems, boot openings) reasonably well |
| ReLU after **second** Conv2D (post first MaxPool) | 14x14 (upsampled 2x to overlay) | More diffuse, and noticeably more likely to light up image **corners/borders** regardless of where the garment actually is |

The shallow layer is what `scripts/gradcam_visualization.py` uses by
default, and what's shown in `results/gradcam_localization.png`.

## Why the deeper layer shows a border effect

This is a real, measurable pattern, not an implementation bug -- it was
checked quantitatively (mean heatmap intensity in the outer 3-pixel border
ring vs. the rest of the image) before settling on the shallow layer for
the main figure, and the gradient computation itself is the same
backward-pass code that's already verified correct by the gradient-check
suite.

The likely mechanism: Fashion-MNIST images are mostly black background
with a centered garment, so the corner regions of every image are zero
almost all the time. A convolution applied to an all-zero patch still
produces `output = bias` after the dot product term vanishes. If a
particular channel in the second conv layer has learned a positive bias,
it will activate at a roughly *constant*, data-independent level
specifically over the regions that are reliably zero across the dataset --
i.e. the corners -- regardless of what garment is actually present. Because
the second conv layer sits after one pooling stage, it has a larger
effective receptive field and more capacity to develop this kind of
constant-region shortcut than the very first conv layer does.

This is a known general phenomenon with zero-padded CNNs (sometimes
discussed under "padding/boundary artifacts"); architectural mitigations
exist (e.g. reflection padding, or excluding border units from
global-average-pool based attribution) but are out of scope here. We treat
it as an honest limitation rather than something to hide: a from-scratch
project is exactly the place to surface this directly rather than only
showing the cherry-picked clean examples.

## Practical takeaway

For this architecture, shallow-layer Grad-CAM is the more trustworthy
localization signal. This is also consistent with the broader Grad-CAM
literature's usual recommendation to use the *last* conv layer in deep
networks (e.g. ResNet-50) -- but that recommendation implicitly assumes a
network deep enough that "last conv layer" still has a reasonably small,
well-trained receptive field relative to the input. In a 2-conv-layer toy
network, "last conv layer" is close enough to the classifier head, and far
enough from the input, that this assumption doesn't hold as cleanly.
