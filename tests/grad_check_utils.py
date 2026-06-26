"""
Numerical gradient checking.

For every parameter and every input, we perturb a single scalar by +-eps,
re-run the forward pass, and compare the resulting finite-difference
derivative against the analytical gradient produced by backward().
This is the standard way to prove a from-scratch backprop implementation
is actually correct, not just "runs without crashing".
"""
import numpy as np


def numerical_gradient(f, x, eps=1e-5):
    """f: function mapping x -> scalar loss. Returns numerical grad, same shape as x."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]

        x[idx] = orig + eps
        fxp = f()

        x[idx] = orig - eps
        fxm = f()

        x[idx] = orig
        grad[idx] = (fxp - fxm) / (2 * eps)
        it.iternext()
    return grad


def relative_error(a, b):
    num = np.abs(a - b)
    denom = np.maximum(np.abs(a) + np.abs(b), 1e-8)
    return np.max(num / denom)
