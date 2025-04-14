import numpy as np
from .activation import Tanh
from .linear import Linear
from .module import Module
from ..tensor import Parameter
from ..tensor_operations import Tensor
import nebtorch


class RNNCell(Module):

    def __init__(
        self, input_size: int, hidden_size: int, bias: bool = True, act: Module = Tanh()
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.act = act

        self.W_ih = Linear(in_features=input_size, out_features=hidden_size, bias=bias)
        self.W_hh = Linear(in_features=hidden_size, out_features=hidden_size, bias=bias)

    def forward(self, x: Tensor, h_prev_t: Parameter = None, scale: Parameter = None):
        if h_prev_t == None:
            batch_size, _ = x.shape
            h_prev_t = Parameter(np.zeros(shape=(batch_size, self.hidden_size)))
        if scale == None:
            h_t = self.act(self.W_ih(x) + self.W_hh(h_prev_t))
        else:
            h_t = self.act(self.W_ih(x) + scale * self.W_hh(h_prev_t))

        return h_t
