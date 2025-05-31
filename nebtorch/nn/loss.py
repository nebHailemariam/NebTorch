from typing import Literal, Optional
from nebtorch.nn.module import Module
from nebtorch.tensor_operations import Tensor
from .activation import Softmax
import numpy as np
from nebtorch.tensor import tensor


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
        return out


class CrossEntropyLoss(Loss):
    def __init__(self):
        super().__init__()
        self.act = Softmax(dim=1)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        probs = self.act(input)

        num_classes = input.shape[1]
        one_hot = tensor(np.eye(num_classes)[target.data])

        # Zero out all probabilities except correct class, then sum to get probability of correct class
        class_probs = (one_hot * probs).sum(axis=1)
        nll_loss = -class_probs.log()

        return nll_loss.mean()
