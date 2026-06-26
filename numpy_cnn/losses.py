"""Loss functions. Each returns (loss_value, gradient_wrt_logits)."""
import numpy as np


def softmax(x):
    x_shift = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(x_shift)
    return exp / np.sum(exp, axis=1, keepdims=True)


def softmax_cross_entropy(logits, y):
    """
    logits: (N, num_classes) raw scores
    y: (N,) integer class labels
    returns: scalar loss (mean over batch), dlogits (N, num_classes)
    """
    N = logits.shape[0]
    probs = softmax(logits)
    log_likelihood = -np.log(np.clip(probs[np.arange(N), y], 1e-12, 1.0))
    loss = np.sum(log_likelihood) / N

    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1
    dlogits /= N
    return loss, dlogits
