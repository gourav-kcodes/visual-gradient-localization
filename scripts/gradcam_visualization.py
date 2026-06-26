"""
Loads the trained model and generates Grad-CAM localization visualizations
for a handful of test images: original image, heatmap overlay, and the
weakly-supervised bounding box derived from thresholding the heatmap.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numpy_cnn import Conv2D, MaxPool2D, Flatten, Dense, ReLU, Dropout, Sequential
from numpy_cnn.data import load_fashion_mnist, CLASS_NAMES
from numpy_cnn.gradcam import compute_gradcam, bbox_from_cam
from train_fashion_mnist import build_model, DATA_DIR, RESULTS_DIR


def load_trained_model():
    model = build_model()
    params = np.load(os.path.join(RESULTS_DIR, "trained_params.npz"))
    for i, layer in enumerate(model.layers):
        for k in getattr(layer, "params", {}):
            layer.params[k] = params[f"layer{i}_{k}"]
    return model


def main(n_examples=8, threshold=0.6):
    np.random.seed(7)
    model = load_trained_model()

    # target_layer_idx: index of the ReLU right after the FIRST Conv2D.
    # Using the shallow layer keeps full 28x28 resolution (no upsampling
    # needed) and empirically gives cleaner, more object-centered heatmaps
    # than the deeper post-pool layer -- see docs/gradcam_notes.md for a
    # shallow-vs-deep comparison and a discussion of the border-activation
    # effect that appears at deeper layers.
    target_layer_idx = 1
    assert isinstance(model.layers[target_layer_idx], ReLU)

    _, _, X_test, y_test = load_fashion_mnist(DATA_DIR)
    idx = np.random.choice(len(X_test), size=n_examples, replace=False)
    x_batch = X_test[idx]
    y_batch = y_test[idx]

    cams, pred_classes = compute_gradcam(model, x_batch, target_layer_idx)

    n_cols = 4
    n_rows = int(np.ceil(n_examples / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.2 * n_cols, 4.0 * n_rows),
        gridspec_kw={"hspace": 0.55, "wspace": 0.15},
    )
    axes = axes.flatten()

    for i in range(n_examples):
        ax = axes[i]
        img = x_batch[i, 0]
        cam = cams[i]
        pred = pred_classes[i]
        true = y_batch[i]

        ax.imshow(img, cmap="gray")
        ax.imshow(cam, cmap="jet", alpha=0.45)

        bbox = bbox_from_cam(cam, threshold=threshold)
        if bbox is not None:
            x_min, y_min, x_max, y_max = bbox
            rect = patches.Rectangle(
                (x_min, y_min), x_max - x_min, y_max - y_min,
                linewidth=1.8, edgecolor="lime", facecolor="none",
            )
            ax.add_patch(rect)

        correct = "correct" if pred == true else "WRONG"
        ax.set_title(f"pred: {CLASS_NAMES[pred]} ({correct})\ntrue: {CLASS_NAMES[true]}", fontsize=8.5, pad=6)
        ax.axis("off")

    for j in range(n_examples, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Grad-CAM heatmaps + weakly-supervised bounding boxes\n"
                 "(gradients from our own from-scratch backward pass, no bbox labels used)",
                 fontsize=11)
    fig.subplots_adjust(top=0.86, bottom=0.03, left=0.02, right=0.98, hspace=0.55, wspace=0.15)
    out_path = os.path.join(RESULTS_DIR, "gradcam_localization.png")
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
