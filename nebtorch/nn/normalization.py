import numpy as np
from nebtorch.nn.module import Module
from nebtorch.tensor import Parameter
from nebtorch.tensor_operations import Tensor


class LayerNorm(Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()

        self.dim = dim
        self.eps = eps

        self.BW = Parameter(np.ones(dim))
        self.Bb = Parameter(np.zeros(dim))

    def forward(self, Z: Tensor):

        mean = Z.mean(axis=-1, keepdims=True)
        var = Z.var(dim=-1, keepdims=True, ddof=0)

        self.NZ = (Z - mean) / ((var + self.eps) ** 0.5)

        out = self.BW * self.NZ + self.Bb

        return out
