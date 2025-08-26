from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..tensor import Tensor


class Module:
    """
    Base class for neural networks.
    Neural network modules should be a subclass of this class.
    """

    def __init__(self):

        self.mode = "train"

    def __call__(self, *args) -> "Tensor":
        return self.forward(*args)

    def forward(self, *args) -> "Tensor":
        raise NotImplemented

    def backward(self, *args) -> None:
        raise NotImplemented

    def parameters(self):
        # Import at runtime to avoid circular dependency error
        from ..tensor import Tensor, Parameter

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
