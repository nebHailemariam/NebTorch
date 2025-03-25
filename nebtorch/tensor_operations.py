from typing import Union
import numpy as np
from .utils import unbroadcast


class Tensor:

    def __init__(
        self, data: Union[np.array, list], requires_grad: bool = False, operation=None
    ) -> None:

        self.data = np.array(data)
        self.requires_grad = requires_grad
        self.operation = operation
        self.children = []
        self.shape = self.data.shape

        if self.requires_grad:
            self.grad = np.zeros_like(data)

    def __repr__(self):
        return f"""({self.data}, requires_grad = {self.requires_grad})"""

    def data(self):
        return self.data

    def backward(self, grad=None, z=None):

        if not self.requires_grad:
            raise "require_grad is set to False"

        if grad is None:
            grad = np.ones_like(self.data)

        self.grad += grad

        if z is not None:
            self.children.remove(z)

        if self.operation:
            if not self.children:
                self.operation.backward(self.grad, self)

    def to_list(self):
        return self.data.tolist()

    def to_array(self):
        return self.data

    def zero_grad(self):
        if not self.requires_grad:
            raise "require_grad is set to False"

        self.grad = np.zeros_like(self.grad)

    def zero_grad_tree(self):

        self.zero_grad()

        if self.operation:
            for parent in self.operation.parents:
                parent.zero_grad_tree()
            self.operation = None

    def __add__(self, other):
        op = Add()
        return op(self, tensor(other))

    def __radd__(self, other):
        op = Add()
        return op(self, tensor(other))

    def __iadd__(self, other):
        op = Add()
        return op(self, tensor(other))


def tensor(data):
    if isinstance(data, Tensor):
        return data
    return Tensor(data)


class Add:
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):
        requires_grad = a.requires_grad or b.requires_grad

        data = a.data + b.data
        out = Tensor(data, requires_grad)

        self.parents = (a, b)

        a.children.append(out)
        b.children.append(out)

        self.context = (a, b)

        return out

    def backward(self, grad_output: Tensor, z):

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output.data, a)
            a.backward(a_grad, z)

        if b.requires_grad:
            b_grad = unbroadcast(grad_output.data, b)
            b.backward(b_grad, z)
