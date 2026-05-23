import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import numpy as np
from dl_library.tensor import Tensor
from dl_library.nn import Linear, tanh, mse_loss


def test_backward_arithmetic():
    a = Tensor(2.0)
    b = Tensor(3.0)
    c = a * b + b
    c.backward()
    assert np.allclose(a.grad, 3.0)
    assert np.allclose(b.grad, 3.0)


def test_linear_shapes():
    layer = Linear(3, 4)
    x = Tensor(np.random.randn(2, 3))
    y = layer(x)
    assert y.data.shape == (2, 4)

    target = Tensor(np.zeros((2, 4)))
    loss = mse_loss(y, target)
    loss.backward()
    assert layer.W.grad.shape == layer.W.data.shape
    assert layer.b.grad.shape == layer.b.data.shape


def test_tanh_backward():
    x = Tensor(np.array([0.5, -1.0]))
    y = tanh(x)
    y.backward()
    expected = 1 - np.tanh(x.data) ** 2
    assert np.allclose(x.grad, expected)


if __name__ == "__main__":
    test_backward_arithmetic()
    test_linear_shapes()
    test_tanh_backward()
    print("OK")
