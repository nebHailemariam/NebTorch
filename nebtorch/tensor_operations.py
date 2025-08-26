from __future__ import annotations
from typing import Literal, Optional, Union
import numpy as np
from .nn.module import Module
from .utils import unbroadcast


class Tensor:
    """A multi-dimentional data structure that supports autograd operations."""

    def __init__(
        self,
        data: np.ndarray,
        requires_grad: bool = False,
        operation: Module | None = None,
    ) -> None:
        """
        Initialize a Tensor with automatic differentiation support.

        Attributes:
            data: A numpy array containing the tensor data
            requires_grad: A boolean flag that enables gradient computation and accumulation during backpropagation
            operation: A reference to the operation that created this tensor, used for building the computation graph
            children: A list of tensors that depend on this tensor (e.g., if C = A + B, then C is a child of both A and B).
                     Helps maintain the computation graph and ensures proper gradient flow during backpropagation.
                     Prevents premature removal of nodes from the computation graph.

                     Example:
                     A = Tensor([1, 2], requires_grad=True)
                     B = Tensor([3, 4], requires_grad=True)
                     C = A + B  # A.children = [C], B.children = [C]
                     D = C * 2  # C.children = [D], D.children = []

                     During backward: D -> C -> A, B (proper order maintained)
            grad: The accumulated gradient for this tensor during backpropagation
        """

        self.data: np.ndarray = np.array(data)
        self.requires_grad: bool = requires_grad
        self.operation: Module | None = operation
        self.children: list[Tensor] = []
        self.shape: tuple = self.data.shape
        self.grad: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"""({self.data}, requires_grad = {self.requires_grad})"""

    def backward(self, grad: np.ndarray | None = None, z: Tensor | None = None) -> None:

        if not self.requires_grad:
            raise Exception("require_grad is set to False")

        if self.grad is None:
            self.grad = np.zeros_like(self.data, dtype=self.data.dtype)

        if grad is None:
            grad = np.ones_like(self.data, dtype=self.data.dtype)

        # Apply unbroadcast to ensure gradient shapes match
        grad = unbroadcast(grad, self)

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

    def to_list(self) -> list:
        return self.data.tolist()

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    def to_array(self) -> np.ndarray:
        return self.data

    def zero_grad(self) -> None:
        if not self.requires_grad:
            raise Exception("require_grad is set to False")

        self.grad = np.zeros_like(self.grad)

    def zero_grad_tree(self) -> None:

        self.zero_grad()

        if self.operation:
            for parent in self.operation.parents:
                parent.zero_grad_tree()
            self.operation = None

    def __add__(self, other: Tensor) -> Tensor:
        op = Add()
        return op(self, tensor(other))

    def __radd__(self, other: Tensor) -> Tensor:
        op = Add()
        return op(self, tensor(other))

    def __iadd__(self, other: Tensor) -> Tensor:
        op = Add()
        return op(self, tensor(other))

    def __sub__(self, other: Tensor) -> Tensor:
        op = Sub()
        return op(self, tensor(other))

    def __rsub__(self, other: Tensor) -> Tensor:
        op = Sub()
        return op(self, tensor(other))

    def __isub__(self, other: Tensor) -> Tensor:
        op = Sub()
        return op(self, tensor(other))

    def __neg__(self) -> Tensor:
        op = Neg()
        return op(self)

    def __mul__(self, other: Tensor) -> Tensor:
        op = Mul()
        return op(self, tensor(other))

    def __rmul__(self, other: Tensor) -> Tensor:
        op = Mul()
        return op(self, tensor(other))

    def __imul__(self, other: Tensor) -> Tensor:
        op = Mul()
        return op(self, tensor(other))

    def __truediv__(self, other: Tensor) -> Tensor:
        op = Div()
        return op(self, tensor(other))

    def __matmul__(self, other: Tensor) -> Tensor:
        op = MatMul()
        return op(self, other)

    def __pow__(self, pow: Union[int, float]) -> Tensor:
        op = Pow()
        return op(self, pow)

    def mean(
        self,
        keepdims: Literal[False, True] = True,
        axis: Optional[int] = None,
    ) -> Tensor:
        op = Mean()
        return op(self, axis=axis, keepdims=keepdims)

    def var(
        self,
        dim: int | None = 0,
        keepdims: Literal[False, True] = False,
        ddof=1,
    ) -> Tensor:
        op = Var()
        return op(self, dim=dim, keepdims=keepdims, ddof=ddof)

    def sum(
        self,
        keepdims: Literal[False, True] = True,
        axis: Optional[int] = None,
    ) -> Tensor:
        op = Sum()
        return op(self, axis=axis, keepdims=keepdims)

    @property
    def T(self) -> Tensor:
        op = Transpose()
        return op(self)

    def transpose(self, axis: tuple) -> Tensor:
        op = Transpose()
        return op(self, axis)

    def reshape(self, shape: tuple) -> Tensor:
        op = Reshape()
        return op(self, shape)

    def log(self) -> Tensor:
        op = Log()
        return op(self)

    def exp(self) -> Tensor:
        op = Exp()
        return op(self)

    def max(
        self, dim: int | None = 0, keepdims: Literal[False, True] = False
    ) -> Tensor:
        op = Max()
        return op(self, dim=dim, keepdims=keepdims)

    def __getitem__(self, key) -> Tensor:
        op = Slice()
        return op(self, key)


def tensor(data) -> Tensor:
    if isinstance(data, Tensor):
        return data
    return Tensor(data)


class Add(Module):
    def __call__(self, a: Tensor, b: Tensor) -> Tensor:
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        requires_grad = a.requires_grad or b.requires_grad

        data = a.data + b.data
        out = Tensor(data, requires_grad, operation=self)

        self.parents = (a, b)

        a.children.append(out)
        b.children.append(out)

        self.context = (a, b)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a)
            a.backward(a_grad, z)

        if b.requires_grad:
            b_grad = unbroadcast(grad_output, b)
            b.backward(b_grad, z)


class Sub(Module):

    def __call__(self, a: Tensor, b: Tensor) -> Tensor:
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        requires_grad = a.requires_grad or b.requires_grad

        self.context = (a, b)

        data = a.data - b.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)
        b.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a)
            a.backward(a_grad, z)
        if b.requires_grad:
            b_grad = unbroadcast(grad_output, b)
            b_grad = -1 * b_grad
            b.backward(b_grad, z)


class Neg(Module):

    def __call__(self, a: Tensor) -> Tensor:
        return self.forward(a)

    def forward(self, a: Tensor) -> Tensor:
        requires_grad = a.requires_grad
        self.context = (a,)

        data = -1 * a.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        (a,) = self.context

        if a.requires_grad:
            a_grad = -1 * unbroadcast(grad_output, a)
            a.backward(a_grad, z)


class Mul(Module):

    def __call__(self, a: Tensor, b: Tensor) -> Tensor:
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        requires_grad = a.requires_grad or b.requires_grad

        self.context = (a, b)

        data = a.data * b.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)
        b.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) * b.data
            a.backward(a_grad, z)
        if b.requires_grad:
            b_grad = unbroadcast(grad_output, b) * a.data
            b.backward(b_grad, z)


class Div(Module):

    def __call__(self, a: Tensor, b: Tensor) -> Tensor:
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        requires_grad = a.requires_grad or b.requires_grad

        self.context = (a, b)

        data = a.data / b.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)
        b.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:
        a, b = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output / b.data, a)
            a.backward(a_grad, z)
        if b.requires_grad:
            b_grad = unbroadcast(grad_output * (-a.data / (b.data * b.data)), b)
            b.backward(b_grad, z)


class MatMul(Module):

    def __call__(self, a: Tensor, b: Tensor) -> Tensor:
        return self.forward(a, b)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        requires_grad = a.requires_grad or b.requires_grad

        self.context = (a, b)

        data = a.data @ b.data
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)
        b.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        a, b = self.context

        if a.requires_grad:
            b_transposed = np.swapaxes(b.data, -2, -1)
            a_grad = unbroadcast(grad_output, a) @ b_transposed
            a.backward(a_grad, z)
        if b.requires_grad:
            a_transposed = np.swapaxes(a.data, -2, -1)
            b_grad = a_transposed @ unbroadcast(grad_output, b)
            b.backward(b_grad, z)


class Transpose(Module):

    def __call__(self, a: Tensor, axis: tuple = None) -> Tensor:
        return self.forward(a, axis)

    def forward(self, a: Tensor, axis: tuple = None) -> Tensor:
        requires_grad = a.requires_grad

        self.context = (a,)
        self.axis = axis

        data = np.transpose(a.data, axis) if axis else a.data.T
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        (a,) = self.context
        axis = self.axis

        if a.requires_grad:
            a_grad = unbroadcast(
                np.transpose(grad_output, axis) if axis else grad_output.T, a
            )
            a.backward(a_grad, z)


class Reshape(Module):

    def __call__(self, a: Tensor, shape: tuple) -> Tensor:
        return self.forward(a, shape)

    def forward(self, a: Tensor, shape: tuple) -> Tensor:

        require_grad = a.requires_grad

        self.context = (a,)
        self.shape = a.shape

        data = a.data.reshape(shape)
        out = Tensor(data, requires_grad=require_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:
        (a,) = self.context
        shape = self.shape

        if a.requires_grad:
            a_grad = unbroadcast(grad_output.reshape(shape), a)
            a.backward(a_grad, z)


class Log(Module):

    def __call__(self, a: Tensor) -> Tensor:
        return self.forward(a)

    def forward(self, a: Tensor) -> Tensor:
        requires_grad = a.requires_grad

        self.context = (a,)

        data = np.log(a.data)
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        (a,) = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) * 1 / a.data
            a.backward(a_grad, z)


class Exp(Module):

    def __call__(self, a: Tensor) -> Tensor:
        return self.forward(a)

    def forward(self, a: Tensor) -> Tensor:
        requires_grad = a.requires_grad

        self.context = (a,)

        data = np.exp(a.data)
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        (a,) = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) * np.exp(a.data)
            a.backward(a_grad, z)


class Pow(Module):

    def __call__(self, a: Tensor, pow: Union[int, float]) -> Tensor:
        return self.forward(a, pow)

    def forward(self, a: Tensor, pow: Union[int, float]) -> Tensor:
        requires_grad = a.requires_grad

        self.context = (a, pow)

        data = a.data**pow
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        a, pow = self.context

        if a.requires_grad:
            a_grad = pow * unbroadcast(grad_output, a) * (a.data ** (pow - 1))
            a.backward(a_grad, z)


class Mean(Module):

    def __call__(
        self,
        a: Tensor,
        keepdims: Literal[False, True] = None,
        axis: Optional[int] = None,
    ) -> Tensor:
        return self.forward(a, keepdims, axis)

    def forward(
        self,
        a: Tensor,
        keepdims: Literal[False, True] = True,
        axis: Optional[int] = None,
    ) -> Tensor:
        requires_grad = a.requires_grad

        self.context = (a,)
        self.axis = axis

        data = np.mean(a.data, axis=axis, keepdims=keepdims)
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        (a,) = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) * np.prod(
                1 / np.array(a.shape)[self.axis]
            )
            a.backward(a_grad, z)


class Var(Module):

    def __call__(
        self,
        a: Tensor,
        dim: int | None = 0,
        keepdims: Literal[False, True] = False,
        ddof=1,
    ) -> Tensor:
        return self.forward(a, dim, keepdims, ddof)

    def forward(
        self,
        a: Tensor,
        dim: int | None = 0,
        keepdims: Literal[False, True] = False,
        ddof=1,
    ) -> Tensor:
        require_grad = a.requires_grad

        self.context = (a,)
        self.dim = dim
        self.keepdims = keepdims
        # Use ddof=1 to match PyTorch's sample variance behavior as the default
        data = np.var(a.data, axis=dim, keepdims=keepdims, ddof=ddof)
        out = Tensor(data, requires_grad=require_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:
        (a,) = self.context

        if a.requires_grad:
            if self.dim is None:
                N = a.data.size
            else:
                N = a.data.shape[self.dim]

            a_grad = (
                unbroadcast(grad_output, a)
                * 2
                * (a.data - a.data.mean(axis=self.dim, keepdims=self.keepdims))
                / (N - 1)
            )
            a.backward(a_grad, z)


class Sum(Module):

    def __call__(
        self,
        a: Tensor,
        keepdims: Literal[False, True] = None,
        axis: Optional[int] = None,
    ) -> Tensor:
        return self.forward(a, keepdims, axis)

    def forward(
        self,
        a: Tensor,
        keepdims: Literal[False, True] = True,
        axis: Optional[int] = None,
    ) -> Tensor:
        requires_grad = a.requires_grad

        self.context = (a,)
        self.axis = axis

        data = np.sum(a.data, axis=axis, keepdims=keepdims)
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        (a,) = self.context

        if a.requires_grad:
            a_grad = unbroadcast(grad_output, a) * np.ones_like(a.data)
            a.backward(a_grad, z)


class Max(Module):

    def __call__(
        self, a: Tensor, dim: int | None = 0, keepdims: Literal[False, True] = False
    ) -> Tensor:
        return self.forward(a, dim, keepdims)

    def forward(
        self, a: Tensor, dim: int | None = 0, keepdims: Literal[False, True] = False
    ) -> Tensor:

        requires_grad = a.requires_grad
        self.context = (a,)
        self.dim = dim
        self.keepdims = keepdims

        data = a.data.max(keepdims=keepdims, axis=dim)
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:

        (a,) = self.context

        if a.requires_grad:

            indices = np.argmax(a.data, keepdims=self.keepdims, axis=self.dim)
            mask = np.zeros_like(a.data)

            np.put_along_axis(mask, indices, 1, axis=self.dim)

            a_grad = unbroadcast(grad_output, a) * mask

            a.backward(a_grad, z)


class Slice(Module):

    def __call__(self, a: Tensor, key) -> Tensor:

        return self.forward(a, key)

    def forward(self, a: Tensor, key) -> Tensor:

        requires_grad = a.requires_grad
        self.context = (a,)
        self.key = key

        data = a.data[key]
        out = Tensor(data, requires_grad=requires_grad, operation=self)

        a.children.append(out)

        return out

    def backward(self, grad_output: np.ndarray, z: Tensor | None = None) -> None:
        (a,) = self.context
        if a.requires_grad:
            a_grad = np.zeros_like(a.data)
            np.add.at(a_grad, self.key, grad_output)
            a.backward(a_grad, z)
