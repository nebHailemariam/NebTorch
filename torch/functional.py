from typing import Union
from utils import Function
from tensor import Tensor
import numpy as np


class Add(Function):
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):

        self.context.save(a, b)
        out = a.data + b.data
        return Tensor(out)

    def backward(self, grad_output: Tensor):

        # a, b = self.context.values

        a_grad = grad_output.data
        b_grad = grad_output.data

        return [Tensor(a_grad), Tensor(b_grad)]


class Sub(Function):
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):

        self.context.save(a, b)
        out = a.data - b.data
        return Tensor(out)

    def backward(self, grad_output: Tensor):

        a, b = self.context.values

        a_grad = grad_output.data
        b_grad = -grad_output.data

        return [Tensor(a_grad), Tensor(b_grad)]


class Mul(Function):
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):

        self.context.save(a, b)
        out = a.data * b.data
        return Tensor(out)

    def backward(self, grad_output: Tensor):

        a, b = self.context.values

        a_grad = b.data * grad_output.data
        b_grad = a.data * grad_output.data

        return [Tensor(a_grad), Tensor(b_grad)]


class Div(Function):
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):

        self.context.save(a, b)
        out = a.data / b.data
        return Tensor(out)

    def backward(self, grad_output: Tensor):

        a, b = self.context.values

        a_grad = 1 / b.data * grad_output.data
        b_grad = -a.data / (b.data**2.0) * grad_output.data

        return [Tensor(a_grad), Tensor(b_grad)]


class Neg(Function):
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor):
        return self.forward(a)

    def forward(self, a: Tensor):

        self.context.save(a)
        out = -a.data
        return Tensor(out)

    def backward(self, grad_output: Tensor):
        a_grad = -grad_output.data[0]
        return [Tensor(a_grad)]


class Pow(Function):
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor, exponent: Union[int, float, Tensor]):
        return self.forward(a, exponent)

    def forward(self, a: Tensor, exponent: Union[int, float, Tensor]):
        if not isinstance(exponent, Tensor):
            exponent = Tensor(exponent)

        self.context.save(a, exponent)
        out = a.data**exponent.data
        return Tensor(out)

    def backward(self, grad_output: Tensor):
        a, exponent = self.context.values
        a_grad = grad_output.data * (exponent.data * (a.data ** (exponent.data - 1)))
        return [Tensor(a_grad)]


class MatMul(Function):
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor, b: Tensor):
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor):

        self.context.save(a, b)
        out = a.data @ b.data
        return Tensor(out)

    def backward(self, grad_output: Tensor):
        a, b = self.context.values
        a_grad = grad_output.data @ b.data.T
        b_grad = a.data.T @ grad_output.data
        return [Tensor(a_grad), Tensor(b_grad)]


class Log(Function):
    def __init__(self):
        super().__init__()

    def __call__(self, a: Tensor):
        return self.forward(a)

    def forward(self, a: Tensor):

        self.context.save(a)
        out = np.log(a.data)
        return Tensor(out)

    def backward(self, grad_output: Tensor):
        a = self.context.values[0]
        a_grad = grad_output.data * (1 / a.data)
        return [Tensor(a_grad)]
