from nebtorch.tensor import Tensor
from .module import Module
import numpy as np


class Upsampling1d(Module):

    def __init__(self, upsampling_factor):
        super().__init__()
        self.upsampling_factor = upsampling_factor

    def forward(self, input: Tensor):

        batch_size, in_channels, input_width = input.shape
        output_width = self.upsampling_factor * (input_width - 1) + 1

        # Todo
        Z = np.zeros((batch_size, in_channels, output_width), dtype=input.data.dtype)

        # Iterate over the input array A and fill the upsampled array Z
        for b in range(batch_size):
            for c in range(in_channels):
                for i in range(input_width):
                    Z[b, c, i * self.upsampling_factor] = input.data[b, c, i]

        out = Tensor(Z, requires_grad=input.requires_grad, operation=self)

        self.context = (input,)
        input.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        (input,) = self.context
        batch_size, in_channels, out_width = grad_output.shape
        input_width = int(((out_width - 1) / self.upsampling_factor) + 1)
        dLdA = np.zeros((batch_size, in_channels, input_width), dtype=grad_output.dtype)

        # Iterate over the output array grad_output and fill the input array dLdA
        for b in range(batch_size):
            for c in range(in_channels):
                for i in range(input_width):
                    dLdA[b, c, i] = grad_output[b, c, i * self.upsampling_factor]

        if input.requires_grad:
            input.backward(dLdA, z)


class Downsample1d:

    def __init__(self, downsampling_factor):
        self.downsampling_factor = downsampling_factor

    def forward(self, input: Tensor):

        batch_size, in_channels, input_width = input.shape

        self.input_width = input_width
        self.context = (input,)
        output_width = int((((input_width - 1) / self.downsampling_factor)) + 1)
        Z = np.zeros(
            (batch_size, in_channels, output_width), dtype=input.data.dtype
        )  # TODO

        # Iterate over the output array grad_output and fill the input array dLdA
        for b in range(batch_size):
            for c in range(in_channels):
                for i in range(output_width):
                    Z[b, c, i] = input.data[b, c, i * self.downsampling_factor]

        out = Tensor(Z, requires_grad=input.requires_grad, operation=self)

        return out

    def backward(self, grad_output: np.array, z):

        batch_size, in_channels, output_width = grad_output.shape
        (input,) = self.context
        # Todo
        dLdA = np.zeros(
            (batch_size, in_channels, self.input_width), dtype=grad_output.dtype
        )  # TODO

        # Iterate over the input array A and fill the upsampled array Z
        for b in range(batch_size):
            for c in range(in_channels):
                for i in range(output_width):
                    dLdA[b, c, i * self.downsampling_factor] = grad_output[b, c, i]

        if input.requires_grad:
            input.backward(dLdA, z)
