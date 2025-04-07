from ..tensor import *


class Module:

    def __init__(self):
        pass

    def __call__(self, *args) -> Tensor:
        return self.forward(*args)

    def forward(self, *args) -> Tensor:
        raise NotImplemented

    def backward(self, *args) -> None:
        raise NotImplemented
