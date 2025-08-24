from nebtorch import Parameter, Tensor
from nebtorch.nn.module import Module
import numpy as np
from nebtorch.nn.upsampling import Downsample1d
from nebtorch.tensor import tensor


class Conv1d_stride1(Module):
    def __init__(self, in_channels, out_channels, kernel_size):

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        self.W = Parameter(
            np.random.normal(0, 1.0, (out_channels, in_channels, kernel_size))
        )
        self.b = Parameter(np.zeros(out_channels))

    def forward(self, input: Tensor):
        self.context = (input,)
        batch_size, in_channels, input_size = input.shape
        output_size = (input_size - self.kernel_size) + 1
        Z = np.zeros(
            (batch_size, self.out_channels, output_size), dtype=input.dtype
        )  # TODO
        # A: batch_size, in_channels, input_size
        # W: out_channels, in_channels, kernel_size
        # Z: batch_size, out_channels, output_size)

        for b in range(batch_size):
            for c in range(self.out_channels):
                for o in range(output_size):
                    filter = self.W.data[
                        c,
                        :,
                    ]
                    window = input.data[b, :, o : o + self.kernel_size]
                    result = (
                        np.sum(np.sum(filter * window, axis=1), axis=0) + self.b.data[c]
                    )
                    Z[b, c, o] = result

        out = Tensor(Z, requires_grad=input.requires_grad, operation=self)

        self.parents = (input,)
        input.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):
        (input,) = self.context

        batch_size, in_channels, input_size = input.shape
        batch_size, out_channels, output_size = grad_output.shape
        out_channels, in_channels, kernel_size = self.W.grad.shape

        # Calculate gradients with respect to weights (dLdW)
        for o in range(out_channels):
            for i in range(in_channels):
                result = np.zeros((kernel_size), dtype=float)
                for k in range(kernel_size):
                    for b in range(batch_size):
                        window = input.data[b, i, k : k + output_size]
                        filter = grad_output[b, o, :]
                        result[k] += np.sum(np.sum(window * filter, axis=0), axis=0)

                self.W.grad[o, i, :] += result

        # Calculate gradient with respect to biases (dLdb)
        self.b.grad = np.sum(np.sum(grad_output, axis=2), axis=0)  # TODO

        # Calculate gradient of loss with respect to input (dLdA)

        W_flipped = np.flip(self.W.data, axis=2)
        # Pad the gradient of loss with respect to Z (grad_output)
        padded_grad_output = np.pad(
            grad_output,
            ((0, 0), (0, 0), (self.kernel_size - 1, self.kernel_size - 1)),
            mode="constant",
            constant_values=0,
        )
        dLdA = np.zeros(
            (batch_size, in_channels, input_size), dtype=grad_output.dtype
        )  # TODO
        padded_grad_output_output_size = padded_grad_output.shape[2]
        padded_grad_output_number_of_moves = (
            padded_grad_output_output_size - self.kernel_size
        ) + 1

        # Calculate gradient of loss with respect to input (dLdA)
        for b in range(batch_size):
            for c in range(in_channels):
                results = np.zeros((padded_grad_output_number_of_moves), dtype=float)
                for s in range(padded_grad_output_number_of_moves):
                    window = padded_grad_output[b, :, s : s + self.kernel_size]
                    flipped_filter = W_flipped[:, c, :]
                    results[s] = np.sum(np.sum(window * flipped_filter, axis=0), axis=0)
                dLdA[b, c, :] = results

        if input.requires_grad:
            input.backward(dLdA, z)


class Conv1d:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0):
        # Do not modify the variable names

        self.stride = stride
        self.padding = padding

        # Initialize Conv1d_stride1() and Downsample1d() instance
        self.conv1d_stride1 = Conv1d_stride1(
            in_channels, out_channels, kernel_size
        )  # TODO
        self.downsample1d = Downsample1d(stride)  # TODO

    def forward(self, input: Tensor):

        # Pad the input appropriately using np.pad() function
        # TODO
        padded_A = tensor(
            np.pad(
                input.data,
                ((0, 0), (0, 0), (int(self.padding), int(self.padding))),
                constant_values=0,
            ),
            requires_grad=input.requires_grad,
        )
        # Call conv1d_stride1
        # TODO
        conv = self.conv1d_stride1.forward(padded_A)

        # Call downsample1d
        out = self.downsample1d.forward(conv)  # TODO

        return out
