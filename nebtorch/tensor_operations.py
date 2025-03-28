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
        self.grad = None

    def __repr__(self):
        return f"""({self.data}, requires_grad = {self.requires_grad})"""

    def backward(self, grad=None, z=None):

        if not self.requires_grad:
            raise Exception("require_grad is set to False")

        if not self.grad:
            self.grad = np.zeros_like(self.data, dtype=self.data.dtype)

        if grad is None:
            grad = np.ones_like(self.data, dtype=self.data.dtype)

        self.grad += grad

        if z is not None:
            if z in self.children:
                self.children.remove(z)
            else:
                raise Exception(
                    "Z is not a child of this tensor. It's likely that the backward was run for this tensor and the child was removed"
                )

        if self.operation:
            if not self.children:
                self.operation.backward(self.grad, self)

    def to_list(self):
        return self.data.tolist()

    def to_array(self):
        return self.data

    def zero_grad(self):
        if not self.requires_grad:
            raise Exception("require_grad is set to False")

        self.grad = np.zeros_like(self.grad)

    def zero_grad_tree(self):

        self.zero_grad()

        if self.operation:
            for parent in self.operation.parents:
                parent.zero_grad_tree()
            self.operation = None

    def __add__(self, other: "Tensor"):
        op = Add()
        return op(self, tensor(other))

    def __radd__(self, other: "Tensor"):
        op = Add()
        return op(self, tensor(other))

    def __iadd__(self, other: "Tensor"):
        op = Add()
        return op(self, tensor(other))

    def __sub__(self, other: "Tensor"):
        op = Sub()
        return op(self, tensor(other))

    def __rsub__(self, other: "Tensor"):
        op = Sub()
        return op(self, tensor(other))

    def __isub__(self, other: "Tensor"):
        op = Sub()
        return op(self, tensor(other))

    def __mul__(self, other: "Tensor"):
        op = Mul()
        return op(self, tensor(other))

    def __rmul__(self, other: "Tensor"):
        op = Mul()
        return op(self, tensor(other))

    def __imul__(self, other: "Tensor"):
        op = Mul()
        return op(self, tensor(other))

    def __truediv__(self, other: "Tensor"):
        op = Div()
        return op(self, tensor(other))

    def __matmul__(self, other: "Tensor"):
        op = MatMul()
        return op(self, other)

    @property
    def T(self):
        op = Transpose()
        return op(self)

    def log(self):
        op = Log()
        return op(self)

    def exp(self):
        op = Exp()
        return op(self)


def tensor(data):
    if isinstance(data, Tensor):
        return data
    return Tensor(data)


class Add:
    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):
        requires_grad = a.requires_grad or b.requires_grad

        data = a.data + b.data
        out = Tensor(data, requires_grad, operation=self)

        self.parents = (a, b)

        a.children.append(out)
        b.children.append(out)

        self.context = (a, b)

        return out

    def backward(self, grad_output: np.array, z):

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a)
            a.backward(a_grad, z)

        if b.requires_grad:
            b_grad = unbroadcast(grad_output, b)
            b.backward(b_grad, z)


class Sub:

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):
        requires_grad = a.requires_grad or b.requires_grad

        self.context = (a, b)

        data = a.data - b.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)
        b.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a)
            a.backward(a_grad, z)
        if b.requires_grad:
            b_grad = unbroadcast(grad_output, b)
            b_grad = -1 * b_grad
            b.backward(b_grad, z)


class Mul:

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):
        requires_grad = a.requires_grad or b.requires_grad

        self.context = (a, b)

        data = a.data * b.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)
        b.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) * b.data
            a.backward(a_grad, z)
        if b.requires_grad:
            b_grad = unbroadcast(grad_output, b) * a.data
            b.backward(b_grad, z)


class Div:

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):
        requires_grad = a.requires_grad or b.requires_grad

        self.context = (a, b)

        data = a.data / b.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)
        b.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) / b.data
            a.backward(a_grad, z)
        if b.requires_grad:
            b_grad = unbroadcast(grad_output, b) * a.data * -(b.data**-2)
            b.backward(b_grad, z)


class MatMul:

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):
        requires_grad = a.requires_grad or b.requires_grad

        self.context = (a, b)

        data = a.data @ b.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)
        b.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) @ b.data.T
            a.backward(a_grad, z)
        if b.requires_grad:
            b_grad = a.data.T @ unbroadcast(grad_output, b)
            b.backward(b_grad, z)


class Transpose:

    def __call__(self, a: Tensor):
        return self.forward(a)

    def forward(self, a: Tensor):
        requires_grad = a.requires_grad

        self.context = (a,)

        data = a.data.T
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        (a,) = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output.T, a)
            a.backward(a_grad, z)


class Log:

    def __call__(self, a: Tensor):
        return self.forward(a)

    def forward(self, a: Tensor):
        requires_grad = a.requires_grad

        self.context = (a,)

        data = np.log(a.data)
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        (a,) = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) * 1 / a.data
            a.backward(a_grad, z)


class Exp:

    def __call__(self, a: Tensor):
        return self.forward(a)

    def forward(self, a: Tensor):
        requires_grad = a.requires_grad

        self.context = (a,)

        data = np.exp(a.data)
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        (a,) = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) * np.exp(a.data)
            a.backward(a_grad, z)
