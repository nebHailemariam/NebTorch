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

        # TODO
        Z = np.zeros((batch_size, in_channels, output_width), dtype=input.dtype)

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


class Downsample1d(Module):

    def __init__(self, downsampling_factor):
        self.downsampling_factor = downsampling_factor

    def forward(self, input: Tensor):

        batch_size, in_channels, input_width = input.shape

        self.input_width = input_width
        self.context = (input,)
        output_width = int((((input_width - 1) / self.downsampling_factor)) + 1)
        Z = np.zeros((batch_size, in_channels, output_width), dtype=input.dtype)  # TODO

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
        # TODO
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


class Upsample2d(Module):

    def __init__(self, upsampling_factor):
        self.upsampling_factor = upsampling_factor

    def forward(self, input: Tensor):
        batch_size, in_channels, input_height, input_width = input.shape

        output_height = self.upsampling_factor * (input_height - 1) + 1
        output_width = self.upsampling_factor * (input_width - 1) + 1

        self.context = (input,)

        # TODO
        Z = np.zeros(
            (batch_size, in_channels, output_height, output_width),
            dtype=input.dtype,
        )

        # Iterate over the input array A and fill the upsampled array Z
        for b in range(batch_size):
            for c in range(in_channels):
                for h in range(input_width):
                    for i in range(input_width):
                        Z[
                            b, c, h * self.upsampling_factor, i * self.upsampling_factor
                        ] = input.data[b, c, h, i]

        out = Tensor(Z, requires_grad=input.requires_grad, operation=self)

        self.parents = (input,)
        input.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        batch_size, in_channels, output_height, out_width = grad_output.shape
        input_height = int(((output_height - 1) / self.upsampling_factor) + 1)
        input_width = int(((out_width - 1) / self.upsampling_factor) + 1)
        (input,) = self.context

        dLdA = np.zeros(
            (batch_size, in_channels, input_height, input_width),
            dtype=grad_output.dtype,
        )  # TODO

        # Iterate over the output array grad_output and fill the input array dLdA
        for b in range(batch_size):
            for c in range(in_channels):
                for h in range(input_height):
                    for i in range(input_width):
                        dLdA[b, c, h, i] = grad_output[
                            b, c, h * self.upsampling_factor, i * self.upsampling_factor
                        ]

        if input.requires_grad:
            input.backward(dLdA, z)


class Downsample2d(Module):

    def __init__(self, downsampling_factor):
        self.downsampling_factor = downsampling_factor
        self.input_height = None
        self.input_width = None

    def forward(self, input: Tensor):

        batch_size, in_channels, input_height, input_width = input.shape
        self.input_height = input_height
        self.input_width = input_width
        self.context = (input,)
        output_height = int((((input_height - 1) / self.downsampling_factor)) + 1)
        output_width = int((((input_width - 1) / self.downsampling_factor)) + 1)
        Z = np.zeros(
            (batch_size, in_channels, output_height, output_width), dtype=input.dtype
        )  # TODO

        # Iterate over the output array dLdZ and fill the input array dLdA
        for b in range(batch_size):
            for c in range(in_channels):
                for h in range(output_height):
                    for i in range(output_width):
                        Z[b, c, h, i] = input.data[
                            b,
                            c,
                            h * self.downsampling_factor,
                            i * self.downsampling_factor,
                        ]
        out = Tensor(Z, requires_grad=input.requires_grad, operation=self)

        self.parents = (input,)
        input.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        batch_size, in_channels, output_height, output_width = grad_output.shape
        (input,) = self.context
        dLdA = np.zeros(
            (batch_size, in_channels, self.input_height, self.input_width),
            dtype=grad_output.dtype,
        )  # TODO

        # Iterate over the input array A and fill the upsampled array Z
        for b in range(batch_size):
            for c in range(in_channels):
                for h in range(output_height):
                    for i in range(output_width):
                        dLdA[
                            b,
                            c,
                            h * self.downsampling_factor,
                            i * self.downsampling_factor,
                        ] = grad_output[b, c, h, i]

        if input.requires_grad:
            input.backward(dLdA, z)
