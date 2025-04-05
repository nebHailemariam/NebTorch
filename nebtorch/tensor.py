import numpy as np
from .tensor_operations import *


def tensor(data, requires_grad=False, operation=None):

    return Tensor(data, requires_grad=requires_grad, operation=operation)


class Parameter(Tensor):

    def __init__(self, data, requires_grad=True, operation=None):
        super().__init__(data, requires_grad, operation)


def zeros(shape, requires_grad=False):

    return Tensor(np.zeros(shape=shape), requires_grad=requires_grad)


def ones(shape, requires_grad=False):

    return Tensor(np.ones(shape=shape), requires_grad=requires_grad)


def zeros_like(other: Tensor, requires_grad=False):

    return Tensor(zeros(other.shape), requires_grad=requires_grad)


def ones_like(other: Tensor, requires_grad=False):

    return Tensor(ones(other.shape), requires_grad=requires_grad)


def randint(low=0, high=None, shape=(1), requires_grad=False):
    if high:
        data = np.random.randint(low, high, shape)
    else:
        data = np.random.randint(low, shape)
    return Tensor(data, requires_grad=requires_grad)


def randint_like(other: Tensor, low=0, high=None, requires_grad=False):
    return randint(low, high, other.shape, requires_grad=requires_grad)
