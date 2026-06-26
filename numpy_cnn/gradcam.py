"""
Grad-CAM, implemented on top of our own from-scratch backward pass
(Selvaraju et al., 2017) -- no PyTorch, no autograd library.

The core idea: to see which spatial regions of a conv feature map
drove a particular class prediction, we need d(class_logit)/d(feature_map).
Since our Sequential model already computes exact gradients via backward(),
we get this for free -- we just run backward() starting from a one-hot
vector at the target class logit, but only back through the layers that
sit AFTER the feature map we care about. Everything before that point
(e.g. the first conv block) doesn't need to be touched.

This also gives a lightweight stand-in for object localization: thresholding
the resulting heatmap and taking its bounding box gives a weakly-supervised
bounding box, without needing a full anchor-box/NMS detection pipeline.
"""
import numpy as np


def _upsample_nearest(cam, out_h, out_w):
    """Nearest-neighbor upsample for a single-channel heatmap, no scipy dependency."""
    h, w = cam.shape
    row_idx = (np.arange(out_h) * h / out_h).astype(int)
    col_idx = (np.arange(out_w) * w / out_w).astype(int)
    return cam[row_idx][:, col_idx]


def compute_gradcam(model, x, target_layer_idx, class_idx=None):
    """
    x: (N, C, H, W) input batch
    target_layer_idx: index into model.layers whose OUTPUT activation we
        treat as the feature map (typically the ReLU right after a conv layer)
    class_idx: (N,) array of target classes per sample. If None, uses the
        model's own top-1 prediction for each sample.

    Returns:
        cams: (N, H_in, W_in) heatmaps, normalized to [0, 1], upsampled to
              input resolution
        class_idx: the class indices actually used
    """
    layers = model.layers

    # --- forward pass, manually, so we can grab the target activation ---
    activations = []
    out = x
    for layer in layers:
        out = layer.forward(out, training=False)
        activations.append(out)
    logits = out
    target_activation = activations[target_layer_idx]  # (N, C, H, W)

    N, num_classes = logits.shape
    if class_idx is None:
        class_idx = np.argmax(logits, axis=1)

    # one-hot gradient seed at the chosen class logit
    dout = np.zeros_like(logits)
    dout[np.arange(N), class_idx] = 1.0

    # backward, but ONLY through the layers after target_layer_idx
    for layer in reversed(layers[target_layer_idx + 1:]):
        dout = layer.backward(dout)
    dA = dout  # gradient of the target class logit w.r.t. target_activation, same shape

    # Grad-CAM weights: global-average-pool the gradient over spatial dims
    alpha = dA.mean(axis=(2, 3))  # (N, C)
    cam = np.einsum("nc,nchw->nhw", alpha, target_activation)  # (N, H, W)
    cam = np.maximum(cam, 0)  # ReLU

    # normalize each sample's heatmap to [0, 1]
    cam_min = cam.min(axis=(1, 2), keepdims=True)
    cam_max = cam.max(axis=(1, 2), keepdims=True)
    cam = (cam - cam_min) / np.maximum(cam_max - cam_min, 1e-8)

    H_in, W_in = x.shape[2], x.shape[3]
    cams_upsampled = np.stack([_upsample_nearest(c, H_in, W_in) for c in cam], axis=0)

    return cams_upsampled, class_idx


def bbox_from_cam(cam, threshold=0.5):
    """
    cam: (H, W) heatmap normalized to [0, 1]
    Returns (x_min, y_min, x_max, y_max) of the region above `threshold`,
    or None if nothing clears the threshold. This is the weakly-supervised
    localization step: no bounding-box labels were ever used to train this --
    it falls out purely from where the classifier's gradient says "this
    region mattered for that class".
    """
    mask = cam >= threshold
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
