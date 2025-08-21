from nebtorch.tensor import Tensor
from .module import Module
import numpy as np


class Upsampling1d(Module):

    def __init__(self, upsampling_factor):
        super().__init__()
        self.upsampling_factor = upsampling_factor

    def forward(self, input: Tensor):
        """
        Argument:
            input (np.array): (batch_size, in_channels, input_width)
        Return:
            out (np.array): (batch_size, in_channels, output_width)
        """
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
        """
        Argument:
            grad_output (np.array): (batch_size, in_channels, output_width)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_width)
        """
        (input_tensor,) = self.context
        batch_size, in_channels, out_width = grad_output.shape
        input_width = int(((out_width - 1) / self.upsampling_factor) + 1)
        dLdA = np.zeros((batch_size, in_channels, input_width), dtype=grad_output.dtype)

        # Iterate over the output array dLdZ and fill the input array dLdA
        for b in range(batch_size):
            for c in range(in_channels):
                for i in range(input_width):
                    dLdA[b, c, i] = grad_output[b, c, i * self.upsampling_factor]

        if input_tensor.requires_grad:
            input_tensor.backward(dLdA, z)
