import numpy as np
from functional import Add, Sub, Mul, Div, Neg, MatMul, Log, Pow


class Tensor:

    def __init__(self, value: np.array):

        self.data: np.array = value

    def __add__(self, other):
        return Add()(self, other)

    def __iadd__(self, other):
        return Add()(self, other)

    def __radd__(self, other):
        return Add()(self, other)

    def __sub__(self, other):
        return Sub()(self, other)

    def __rsub__(self, other):
        return Sub()(self, other)

    def __isub__(self, other):
        return Sub()(self, other)

    def __mul__(self, other):
        return Mul()(self, other)

    def __rmul__(self, other):
        return Mul()(self, other)

    def __imul__(self, other):
        return Mul()(self, other)

    def __truediv__(self, other):
        return Div()(self, other)

    def __neg__(self):
        return Neg()(self)

    def __matmul__(self, other):
        return MatMul(self, other)

    def log(self):
        return Log()(self)

    def pow(self):
        return Pow()(self)
