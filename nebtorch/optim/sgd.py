from nebtorch.tensor import Parameter
from .optimizer import Optimizer
from typing import List
import numpy as np


class SGD(Optimizer):

    def __init__(self, parameters: List[Parameter], lr=0.1, memontem=0):
        super().__init__()

        self.params = parameters
        self.lr = lr
        self.memontem = memontem
        if memontem:
            self.velocity = [np.zeros_like(param.data) for param in self.params]

    def step(self):

        for idx in range(len(self.params)):

            if self.memontem == 0:
                self.params[idx].data = (
                    self.params[idx].data - self.lr * self.params[idx].grad
                )
            else:
                self.velocity[idx] = (
                    self.memontem * self.velocity[idx] + self.params[idx].grad
                )
                self.params[idx].data = (
                    self.params[idx].data - self.lr * self.velocity[idx]
                )
