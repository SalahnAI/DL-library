import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
from dl_library.tensor import Tensor
from dl_library.nn import Module, Linear, tanh, mse_loss
from dl_library.optim import SGD


class MLP(Module):
    def __init__(self):
        self.l1 = Linear(2, 8)
        self.l2 = Linear(8, 1)

    def forward(self, x):
        return self.l2(tanh(self.l1(x)))


def main():
    np.random.seed(0)

    X = Tensor(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32))
    y = Tensor(np.array([[0], [1], [1], [0]], dtype=np.float32))

    model = MLP()
    opt = SGD(model.parameters(), lr=0.1)

    for epoch in range(2000):
        pred = model(X)
        loss = mse_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % 200 == 0:
            print(f"epoch {epoch:4d}  loss = {float(loss.data):.4f}")

    print("\nfinal predictions vs target:")
    final = model(X).data
    for xi, pi, yi in zip(X.data, final, y.data):
        print(f"  {xi} -> {pi[0]:+.3f}   (target {yi[0]})")


if __name__ == "__main__":
    main()
