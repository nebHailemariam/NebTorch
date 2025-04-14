import numpy as np
import nebtorch
from nebtorch.nn.activation import Sigmoid, Tanh
from nebtorch.nn.linear import Linear
from nebtorch.nn.module import Module
from nebtorch.nn.rnn import RNNCell
from nebtorch.tensor import Parameter
from nebtorch.tensor_operations import Tensor


class GRUCell(Module):

    def __init__(self, input_size: int, hidden_size: int, bias: bool = True):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.r = RNNCell(
            input_size=input_size, hidden_size=hidden_size, bias=True, act=Sigmoid()
        )
        self.z = RNNCell(
            input_size=input_size, hidden_size=hidden_size, bias=True, act=Sigmoid()
        )
        self.n = RNNCell(
            input_size=input_size, hidden_size=hidden_size, bias=True, act=Tanh()
        )

    def forward(self, x: Tensor, h_prev_t: Parameter = None):
        if h_prev_t == None:
            batch_size, _ = x.shape
            h_prev_t = Parameter(np.zeros(shape=(batch_size, self.hidden_size)))

        rt = self.r(x, h_prev_t)
        zt = self.z(x, h_prev_t)
        nt = self.n(x, h_prev_t, rt)

        h_t = (nebtorch.ones_like(zt) - zt) * nt + zt * h_prev_t

        return h_t
