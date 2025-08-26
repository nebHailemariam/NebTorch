from .module import *
import numpy as np
from ..tensor import Tensor, Parameter


class Linear(Module):

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()

        self.W = Parameter(
            np.random.uniform(
                -np.sqrt(1 / in_features),
                np.sqrt(1 / in_features),
                size=(out_features, in_features),
            ),
        )
        if bias:
            self.b = Parameter(
                np.random.uniform(
                    -np.sqrt(1 / in_features),
                    np.sqrt(1 / in_features),
                    size=(out_features),
                )
            )
        else:
            self.b = Parameter(np.zeros((out_features)))

    def forward(self, x: Tensor):
        out = x @ self.W.T + self.b
        return out
