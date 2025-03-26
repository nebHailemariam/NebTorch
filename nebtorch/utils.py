import numpy as np


def unbroadcast(grad: np.array, a):
    grad_dim = len(grad.shape)
    in_dim = len(a.shape)

    # Reduce dimension of the grad tensor to match the input
    for _ in range(grad_dim - in_dim):
        grad = grad.sum(axis=0)

    # Iterate through the dimension of tensor a.
    # If a (NxM) Axis: 0, Size: N Axis: 1, Size: M
    for n, dim in enumerate(a.shape):
        if dim == 1:
            grad = grad.sum(axis=n, keepdims=True)
    return grad
