"""
Core neural network layers, implemented from scratch in NumPy.

Every layer follows the same interface:
    forward(x, training=True)  -> out
    backward(dout)             -> dx
Layers with learnable parameters expose `.params` and `.grads` dicts
with matching keys, which the optimizer updates in place.
"""
import numpy as np
from .utils import im2col, col2im, get_output_shape


def _pair(v):
    return (v, v) if isinstance(v, int) else v


class Layer:
    """Base class. Layers with no parameters can just use these defaults."""
    params = {}
    grads = {}

    def forward(self, x, training=True):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError


class Conv2D(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        KH, KW = _pair(kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.KH, self.KW = KH, KW
        self.stride = stride
        self.padding = padding

        # He initialization, good default for ReLU networks.
        fan_in = in_channels * KH * KW
        scale = np.sqrt(2.0 / fan_in)
        W = np.random.randn(out_channels, in_channels, KH, KW).astype(np.float64) * scale
        b = np.zeros(out_channels, dtype=np.float64)

        self.params = {"W": W, "b": b}
        self.grads = {"W": np.zeros_like(W), "b": np.zeros_like(b)}
        self._cache = None

    def forward(self, x, training=True):
        N, C, H, W = x.shape
        KH, KW = self.KH, self.KW
        col = im2col(x, KH, KW, self.stride, self.padding)  # (C*KH*KW, H_out*W_out*N)

        W_row = self.params["W"].reshape(self.out_channels, -1)  # (C_out, C*KH*KW)
        out = W_row @ col + self.params["b"].reshape(-1, 1)      # (C_out, H_out*W_out*N)

        H_out, W_out = get_output_shape(H, W, KH, KW, self.stride, self.padding)
        out = out.reshape(self.out_channels, H_out, W_out, N).transpose(3, 0, 1, 2)

        self._cache = (col, x.shape)
        return out

    def backward(self, dout):
        col, x_shape = self._cache
        N, C_out, H_out, W_out = dout.shape

        dout_reshaped = dout.transpose(1, 2, 3, 0).reshape(C_out, -1)  # (C_out, H_out*W_out*N)

        dW = dout_reshaped @ col.T
        self.grads["W"] = dW.reshape(self.params["W"].shape)
        self.grads["b"] = dout_reshaped.sum(axis=1)

        W_row = self.params["W"].reshape(self.out_channels, -1)
        dcol = W_row.T @ dout_reshaped  # (C*KH*KW, H_out*W_out*N)

        dx = col2im(dcol, x_shape, self.KH, self.KW, self.stride, self.padding)
        return dx


class MaxPool2D(Layer):
    def __init__(self, pool_size=2, stride=None):
        self.KH, self.KW = _pair(pool_size)
        self.stride = stride if stride is not None else self.KH
        self._cache = None

    def forward(self, x, training=True):
        N, C, H, W = x.shape
        x_reshaped = x.reshape(N * C, 1, H, W)
        col = im2col(x_reshaped, self.KH, self.KW, self.stride, pad=0)  # (KH*KW, H_out*W_out*N*C)

        max_idx = np.argmax(col, axis=0)
        out = col[max_idx, np.arange(col.shape[1])]

        H_out, W_out = get_output_shape(H, W, self.KH, self.KW, self.stride, 0)
        out = out.reshape(H_out, W_out, N, C).transpose(2, 3, 0, 1)

        self._cache = (max_idx, col.shape, x.shape)
        return out

    def backward(self, dout):
        max_idx, col_shape, x_shape = self._cache
        N, C, H, W = x_shape
        H_out, W_out = dout.shape[2], dout.shape[3]

        dout_flat = dout.transpose(2, 3, 0, 1).reshape(-1)  # matches (H_out,W_out,N,C) flatten order
        dcol = np.zeros(col_shape, dtype=dout.dtype)
        dcol[max_idx, np.arange(col_shape[1])] = dout_flat

        dx_reshaped = col2im(dcol, (N * C, 1, H, W), self.KH, self.KW, self.stride, pad=0)
        return dx_reshaped.reshape(N, C, H, W)


class Flatten(Layer):
    def __init__(self):
        self._shape = None

    def forward(self, x, training=True):
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self._shape)


class Dense(Layer):
    def __init__(self, in_features, out_features):
        scale = np.sqrt(2.0 / in_features)
        W = np.random.randn(in_features, out_features).astype(np.float64) * scale
        b = np.zeros(out_features, dtype=np.float64)
        self.params = {"W": W, "b": b}
        self.grads = {"W": np.zeros_like(W), "b": np.zeros_like(b)}
        self._x = None

    def forward(self, x, training=True):
        self._x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        self.grads["W"] = self._x.T @ dout
        self.grads["b"] = dout.sum(axis=0)
        return dout @ self.params["W"].T


class ReLU(Layer):
    def __init__(self):
        self._mask = None

    def forward(self, x, training=True):
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout):
        return dout * self._mask


class Dropout(Layer):
    """Inverted dropout. Active only during training."""

    def __init__(self, p=0.5):
        self.p = p
        self._mask = None

    def forward(self, x, training=True):
        if not training or self.p == 0:
            self._mask = np.ones_like(x)
            return x
        self._mask = (np.random.rand(*x.shape) > self.p) / (1.0 - self.p)
        return x * self._mask

    def backward(self, dout):
        return dout * self._mask


class BatchNorm2D(Layer):
    """Per-channel batch normalization for (N, C, H, W) feature maps."""

    def __init__(self, num_channels, eps=1e-5, momentum=0.9):
        self.eps = eps
        self.momentum = momentum
        gamma = np.ones(num_channels, dtype=np.float64)
        beta = np.zeros(num_channels, dtype=np.float64)
        self.params = {"gamma": gamma, "beta": beta}
        self.grads = {"gamma": np.zeros_like(gamma), "beta": np.zeros_like(beta)}
        self.running_mean = np.zeros(num_channels, dtype=np.float64)
        self.running_var = np.ones(num_channels, dtype=np.float64)
        self._cache = None

    def forward(self, x, training=True):
        N, C, H, W = x.shape
        if training:
            mean = x.mean(axis=(0, 2, 3))
            var = x.var(axis=(0, 2, 3))
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            mean = self.running_mean
            var = self.running_var

        m = mean.reshape(1, C, 1, 1)
        v = var.reshape(1, C, 1, 1)
        x_norm = (x - m) / np.sqrt(v + self.eps)
        out = self.params["gamma"].reshape(1, C, 1, 1) * x_norm + self.params["beta"].reshape(1, C, 1, 1)

        if training:
            self._cache = (x, x_norm, mean, var, N, H, W)
        return out

    def backward(self, dout):
        x, x_norm, mean, var, N, H, W = self._cache
        C = x.shape[1]
        gamma = self.params["gamma"].reshape(1, C, 1, 1)
        std_inv = 1.0 / np.sqrt(var.reshape(1, C, 1, 1) + self.eps)

        self.grads["gamma"] = (dout * x_norm).sum(axis=(0, 2, 3))
        self.grads["beta"] = dout.sum(axis=(0, 2, 3))

        m = N * H * W
        dx_norm = dout * gamma
        dx = (1.0 / m) * std_inv * (
            m * dx_norm
            - dx_norm.sum(axis=(0, 2, 3), keepdims=True)
            - x_norm * (dx_norm * x_norm).sum(axis=(0, 2, 3), keepdims=True)
        )
        return dx
