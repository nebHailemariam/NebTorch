import numpy as np
from nebtorch.nn.module import Module
from nebtorch.tensor_operations import Tensor


class Dropout(Module):

    def __init__(self, p=0.5):
        super().__init__()

        self.p = p

    def forward(self, Z: Tensor) -> Tensor:

        if self.mode == "train":
            mask = Tensor(np.random.binomial(1, self.p, size=Z.data.shape) < self.p)
            Z = (mask * Z) / (1 - self.p)
            return Z
        else:
            return Z
