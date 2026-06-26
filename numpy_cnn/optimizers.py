"""Optimizers operate on a list of layers, reading layer.params/layer.grads.

State is keyed by list index, not id(layer) -- id() is just a memory
address and is not stable across pickling/unpickling or across process
boundaries, which breaks checkpoint/resume. Index is stable as long as
the same layer list (same order) is passed in on reconstruction, which
holds since both model and optimizer iterate layers in construction order.
"""
import numpy as np


class SGD:
    def __init__(self, layers, lr=0.01, momentum=0.0):
        self.layers = [l for l in layers if getattr(l, "params", None)]
        self.lr = lr
        self.momentum = momentum
        self.velocity = {
            i: {k: np.zeros_like(v) for k, v in layer.params.items()}
            for i, layer in enumerate(self.layers)
        }

    def step(self):
        for i, layer in enumerate(self.layers):
            v = self.velocity[i]
            for key in layer.params:
                v[key] = self.momentum * v[key] - self.lr * layer.grads[key]
                layer.params[key] += v[key]


class Adam:
    def __init__(self, layers, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.layers = [l for l in layers if getattr(l, "params", None)]
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {
            i: {k: np.zeros_like(v) for k, v in layer.params.items()}
            for i, layer in enumerate(self.layers)
        }
        self.v = {
            i: {k: np.zeros_like(v) for k, v in layer.params.items()}
            for i, layer in enumerate(self.layers)
        }

    def step(self):
        self.t += 1
        for i, layer in enumerate(self.layers):
            m, v = self.m[i], self.v[i]
            for key in layer.params:
                g = layer.grads[key]
                m[key] = self.beta1 * m[key] + (1 - self.beta1) * g
                v[key] = self.beta2 * v[key] + (1 - self.beta2) * (g ** 2)
                m_hat = m[key] / (1 - self.beta1 ** self.t)
                v_hat = v[key] / (1 - self.beta2 ** self.t)
                layer.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
