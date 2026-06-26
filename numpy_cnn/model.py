"""Sequential model: chains layers together for forward/backward passes."""
import numpy as np
from .losses import softmax_cross_entropy


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x, training=True):
        for layer in self.layers:
            x = layer.forward(x, training=training)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def predict(self, x, batch_size=256):
        """Forward pass in eval mode, batched to bound memory use."""
        preds = []
        for start in range(0, x.shape[0], batch_size):
            logits = self.forward(x[start:start + batch_size], training=False)
            preds.append(logits)
        return np.concatenate(preds, axis=0)

    def loss_and_backward(self, x, y):
        logits = self.forward(x, training=True)
        loss, dlogits = softmax_cross_entropy(logits, y)
        self.backward(dlogits)
        return loss, logits

    def params_and_grads(self):
        for layer in self.layers:
            if getattr(layer, "params", None):
                yield layer
