from ..tensor import *


class Module:

    def __init__(self):

        self.mode = "train"

    def __call__(self, *args) -> Tensor:
        return self.forward(*args)

    def forward(self, *args) -> Tensor:
        raise NotImplemented

    def backward(self, *args) -> None:
        raise NotImplemented

    def parameters(self):

        params = []

        for _, param in self.__dict__.items():
            if isinstance(param, Module):
                params += param.parameters()
            elif (
                isinstance(param, Tensor) or isinstance(param, Parameter)
            ) and param.requires_grad:
                params += [param]

        return params

    def train(self):
        self.mode = "train"

        for _, param in self.__dict__.items():
            if isinstance(param, Module):
                param.train()
        return

    def eval(self):
        self.mode = "eval"

        for _, param in self.__dict__.items():
            if isinstance(param, Module):
                param.train()
        return
