from nebtorch.tensor import Parameter, tensor
from nebtorch.nn.module import Module
from nebtorch.nn import Linear
from nebtorch.nn import Tensor
from nebtorch.utils import unbroadcast
import numpy as np
import scipy


class Sigmoid(Module):

    def forward(self, z: Tensor) -> Tensor:
        out = tensor(np.ones((1, 1))) / (tensor(np.ones((1, 1))) + (-z).exp())
        return out


class Tanh(Module):

    def forward(self, z: Tensor) -> Tensor:

        out = ((z).exp() - (-z).exp()) / ((z).exp() + (-z).exp())
        return out


class Softmax(Module):

    def __init__(self, dim: int):
        self.dim = dim

    def forward(self, z: Tensor) -> Tensor:
        z_max = z.max(dim=self.dim, keepdims=True)
        z = z - tensor(z_max.data)
        out = z.exp() / (z.exp().sum(axis=self.dim, keepdims=True))
        return out


class ReLU(Module):

    def forward(self, z: Tensor) -> Tensor:

        mask = tensor(np.where(z.data < 0, 0, 1))
        out = z * mask

        return out


class GELU(Module):

    def forward(self, z: Tensor) -> Tensor:
        requires_grad = z.requires_grad

        data = 0.5 * z.data * (1 + scipy.special.erf(z.data / np.sqrt(2)))
        out = tensor(data, requires_grad=requires_grad, operation=self)

        self.parents = (z,)

        z.children.append(out)

        self.context = (z,)
        return out

    def backward(self, grad_output: np.array, z) -> None:

        (z_input,) = self.context
        if z.requires_grad:
            z_input_grad = unbroadcast(grad_output, z_input)

            z_input_grad = z_input_grad * (
                0.5 * z_input.data * (1 + scipy.special.erf(z_input.data / np.sqrt(2)))
            )
            +(z_input.data) / (np.sqrt(2 * np.pi)) * np.exp((-z_input.data**2) / 2)

            z_input.backward(z_input_grad, z)
