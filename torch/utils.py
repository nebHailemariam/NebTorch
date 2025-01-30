from typing import List
from tensor import Tensor


class ContextManager:

    def __init__(self):
        self.values = []

    def save(self, *tensors: List[Tensor]):

        for tensor in tensors:
            self.values.append(tensor)


class Function:
    def __init__(self):
        self.context = ContextManager()

    def __call__(self, *args):
        return self.forward(args)

    def forward(self, *args: List[Tensor]):
        raise NotImplemented

    def backward(self, grad_output):
        raise NotImplemented
