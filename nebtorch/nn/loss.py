from typing import Literal, Optional
from nebtorch.nn.module import Module
from nebtorch.tensor_operations import Tensor


class Loss(Module):

    def __init__(self):
        super().__init__()

    def __call__(self, *args):
        return self.forward(*args)

    def forward(self, *args):
        raise NotImplementedError


class MSELoss(Loss):
    def __init__(self, reduction: Literal["sum", "mean", None] = None):
        super().__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor):
        se = (input - target) ** 2

        if self.reduction == "mean" or self.reduction == None:
            out = se.mean()
        else:
            out = se.sum()
        print("Yeah", se, out)
        return out
