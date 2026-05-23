import numpy as np
from dl_library.tensor import Tensor


class Module:
    def parameters(self):
        params = []
        for v in self.__dict__.values():
            if isinstance(v, Tensor):
                params.append(v)
            elif isinstance(v, Module):
                params.extend(v.parameters())
        return params

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    def __init__(self, in_features, out_features):
        self.W = Tensor(np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features))
        self.b = Tensor(np.zeros(out_features))

    def forward(self, x):
        return x @ self.W + self.b


def tanh(x):
    out = Tensor(np.tanh(x.data), (x,), "tanh")

    def _backward():
        x.grad += (1 - out.data**2) * out.grad
    out._backward = _backward
    return out


def mse_loss(pred, target):
    diff = pred.data - target.data
    out = Tensor(np.mean(diff**2), (pred, target), "mse")

    def _backward():
        g = (2.0 / diff.size) * diff * out.grad
        pred.grad += g
        target.grad -= g
    out._backward = _backward
    return out
