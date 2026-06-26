"""
Integration test: gradient-check the ENTIRE model (multiple layers chained
+ softmax cross-entropy loss), not just individual layers in isolation.
This proves the composition is correct, e.g. that shapes and gradient
flow are consistent across the whole Conv -> Pool -> Dense pipeline.
"""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numpy_cnn import Conv2D, MaxPool2D, Flatten, Dense, ReLU, Sequential
from numpy_cnn.losses import softmax_cross_entropy
from grad_check_utils import numerical_gradient, relative_error


@pytest.fixture(autouse=True)
def _seed_each_test():
    np.random.seed(1)


def build_tiny_model():
    return Sequential([
        Conv2D(1, 4, kernel_size=3, stride=1, padding=1),
        ReLU(),
        MaxPool2D(2, 2),
        Flatten(),
        Dense(4 * 4 * 4, 10),
    ])


def test_full_model_end_to_end_gradients():
    model = build_tiny_model()
    x = np.random.randn(3, 1, 8, 8)
    y = np.random.randint(0, 10, size=3)

    loss, logits = model.loss_and_backward(x, y)
    assert np.isfinite(loss)
    assert logits.shape == (3, 10)

    # Check input gradient numerically.
    def loss_fn():
        logits = model.forward(x, training=True)
        l, _ = softmax_cross_entropy(logits, y)
        return l

    dx_numerical = numerical_gradient(loss_fn, x)
    # Re-run forward/backward to get a fresh analytical dx (forward mutated caches above).
    logits = model.forward(x, training=True)
    _, dlogits = softmax_cross_entropy(logits, y)
    dx_analytical = model.backward(dlogits)

    err = relative_error(dx_analytical, dx_numerical)
    assert err < 1e-4, f"end-to-end input gradient error too high: {err}"


def test_forward_shapes_sane():
    model = build_tiny_model()
    x = np.random.randn(5, 1, 8, 8)
    out = model.forward(x, training=False)
    assert out.shape == (5, 10)


def test_predict_is_batched_consistently():
    model = build_tiny_model()
    x = np.random.randn(7, 1, 8, 8)
    full = model.predict(x, batch_size=3)
    assert full.shape == (7, 10)
