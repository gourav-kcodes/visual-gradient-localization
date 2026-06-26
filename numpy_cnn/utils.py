"""
Utility functions for the numpy_cnn package.

Includes the im2col / col2im transforms that let us implement Conv2D
as a single matrix multiplication instead of nested Python loops.
"""
import numpy as np


def get_output_shape(H, W, KH, KW, stride, pad):
    H_out = (H + 2 * pad - KH) // stride + 1
    W_out = (W + 2 * pad - KW) // stride + 1
    return H_out, W_out


def im2col(x, KH, KW, stride=1, pad=0):
    """
    Rearranges image blocks into columns so convolution becomes a matmul.

    x: (N, C, H, W)
    returns: cols of shape (C*KH*KW, N*H_out*W_out)
    """
    N, C, H, W = x.shape
    H_out, W_out = get_output_shape(H, W, KH, KW, stride, pad)

    x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")

    # Build index grids for every sliding window position.
    i0 = np.repeat(np.arange(KH), KW)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(H_out), W_out)

    j0 = np.tile(np.arange(KW), KH * C)
    j1 = stride * np.tile(np.arange(W_out), H_out)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)

    k = np.repeat(np.arange(C), KH * KW).reshape(-1, 1)

    cols = x_padded[:, k, i, j]  # (N, C*KH*KW, H_out*W_out)
    cols = cols.transpose(1, 2, 0).reshape(C * KH * KW, -1)
    return cols


def col2im(cols, x_shape, KH, KW, stride=1, pad=0):
    """
    Inverse of im2col: scatter-adds gradient columns back into image shape.

    cols: (C*KH*KW, N*H_out*W_out)
    x_shape: original (N, C, H, W) shape (before padding)
    returns: dx of shape x_shape
    """
    N, C, H, W = x_shape
    H_padded, W_padded = H + 2 * pad, W + 2 * pad
    x_padded = np.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)

    H_out, W_out = get_output_shape(H, W, KH, KW, stride, pad)

    i0 = np.repeat(np.arange(KH), KW)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(H_out), W_out)

    j0 = np.tile(np.arange(KW), KH * C)
    j1 = stride * np.tile(np.arange(W_out), H_out)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)

    k = np.repeat(np.arange(C), KH * KW).reshape(-1, 1)

    cols_reshaped = cols.reshape(C * KH * KW, H_out * W_out, N).transpose(2, 0, 1)

    np.add.at(x_padded, (slice(None), k, i, j), cols_reshaped)

    if pad == 0:
        return x_padded
    return x_padded[:, :, pad:-pad, pad:-pad]


def one_hot(y, num_classes):
    out = np.zeros((y.shape[0], num_classes))
    out[np.arange(y.shape[0]), y] = 1
    return out


def iterate_minibatches(X, y, batch_size, shuffle=True, seed=None):
    N = X.shape[0]
    idx = np.arange(N)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    for start in range(0, N, batch_size):
        excerpt = idx[start:start + batch_size]
        yield X[excerpt], y[excerpt]
