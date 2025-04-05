from nebtorch.tensor import tensor
from nebtorch.nn.module import Module
from nebtorch.nn import Tensor
import numpy as np


class Sigmoid(Module):

    def forward(self, z: Tensor) -> Tensor:
        out = tensor(np.ones((1, 1))) / (tensor(np.ones((1, 1))) + (-z).exp())
        return out


class Tanh(Module):

    def forward(self, z: Tensor) -> Tensor:

        out = ((z).exp() - (-z).exp()) / ((z).exp() + (-z).exp())
        return out


class Softmax(Module):

    def forward(self, z: Tensor) -> Tensor:

        out = z.exp() / (z.exp().sum(axis=1))
        return out
