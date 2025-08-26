from typing import List
from nebtorch.tensor import Parameter


class Optimizer:
    def __init__(self, parameters: List[Parameter]):
        self.params = parameters
        pass

    def __call__(self, *args, **kwds):
        return self.step()

    def step(self, *args):
        raise NotImplemented

    def zero_grad(self):
        for idx in range(len(self.params)):
            self.params[idx].grad = None
