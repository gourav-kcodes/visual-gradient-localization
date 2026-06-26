"""
Gradient checks for every layer in numpy_cnn.

Strategy (standard trick, e.g. used in CS231n assignments):
for a layer y = f(x), and a fixed upstream gradient `dout`, the scalar
    L = sum(f(x) * dout)
has dL/dx exactly equal to the vector-Jacobian product backward(dout).
So we numerically differentiate L w.r.t. x (and each parameter) and
compare against what layer.backward() actually returns.

A relative error below ~1e-6 for float64 is considered a pass; we use
1e-5 as a safety margin for the slightly less numerically clean layers
(BatchNorm, Conv2D via im2col).
"""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numpy_cnn.layers import Conv2D, MaxPool2D, Dense, ReLU, BatchNorm2D, Flatten
from grad_check_utils import numerical_gradient, relative_error

TOL = 1e-5


@pytest.fixture(autouse=True)
def _seed_each_test():
    # Re-seed before every test so global RNG state from other test modules
    # (or test execution order) never leaks in and makes results non-reproducible.
    np.random.seed(0)


def check_layer(layer, x, dout):
    """Runs forward/backward, checks dx and every param grad numerically."""
    out = layer.forward(x.copy(), training=True)
    assert out.shape == dout.shape, f"shape mismatch: {out.shape} vs {dout.shape}"

    dx_analytical = layer.backward(dout)

    def loss_fn():
        out = layer.forward(x, training=True)
        return np.sum(out * dout)

    dx_numerical = numerical_gradient(loss_fn, x)
    err = relative_error(dx_analytical, dx_numerical)
    assert err < TOL, f"dx relative error too high: {err}"

    for key in getattr(layer, "params", {}):
        grad_analytical = layer.grads[key]
        grad_numerical = numerical_gradient(loss_fn, layer.params[key])
        err = relative_error(grad_analytical, grad_numerical)
        assert err < TOL, f"d{key} relative error too high: {err}"


def test_dense_gradients():
    layer = Dense(6, 4)
    x = np.random.randn(5, 6)
    dout = np.random.randn(5, 4)
    check_layer(layer, x, dout)


def test_relu_gradients():
    layer = ReLU()
    x = np.random.randn(8, 10)
    x[np.abs(x) < 1e-2] += 0.5  # avoid kink exactly at zero
    dout = np.random.randn(8, 10)
    check_layer(layer, x, dout)


def test_flatten_gradients():
    layer = Flatten()
    x = np.random.randn(3, 2, 4, 4)
    dout = np.random.randn(3, 32)
    check_layer(layer, x, dout)


def test_conv2d_gradients_no_padding():
    layer = Conv2D(in_channels=2, out_channels=3, kernel_size=3, stride=1, padding=0)
    x = np.random.randn(2, 2, 5, 5)
    dout = np.random.randn(2, 3, 3, 3)  # (5-3)/1+1 = 3
    check_layer(layer, x, dout)


def test_conv2d_gradients_with_padding_and_stride():
    layer = Conv2D(in_channels=3, out_channels=4, kernel_size=3, stride=2, padding=1)
    x = np.random.randn(2, 3, 7, 7)
    # H_out = (7 + 2*1 - 3)//2 + 1 = 4
    dout = np.random.randn(2, 4, 4, 4)
    check_layer(layer, x, dout)


def test_maxpool2d_gradients():
    layer = MaxPool2D(pool_size=2, stride=2)
    x = np.random.randn(2, 3, 6, 6) * 5  # scale up to reduce chance of near-ties
    dout = np.random.randn(2, 3, 3, 3)
    check_layer(layer, x, dout)


def test_batchnorm2d_gradients():
    layer = BatchNorm2D(num_channels=3)
    x = np.random.randn(4, 3, 4, 4)
    dout = np.random.randn(4, 3, 4, 4)
    check_layer(layer, x, dout)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
