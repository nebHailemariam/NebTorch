import numpy as np
from nebtorch.nn.upsampling import Downsample2d
from nebtorch.tensor_operations import Tensor
from nebtorch.nn.module import Module


class MaxPool2d_stride1(Module):

    def __init__(self, kernel):
        self.kernel = kernel
        input = None

    def forward(self, input: Tensor):

        self.context = (input,)
        batch_size, in_channels, input_width, input_height = input.shape
        output_width = input_width - self.kernel + 1
        output_height = input_height - self.kernel + 1
        Z = np.zeros((batch_size, in_channels, output_width, output_height))

        for b in range(batch_size):
            for c in range(in_channels):
                for o in range(output_width):
                    for h in range(output_height):
                        Z[b, c, o, h] = np.max(
                            input.data[b, c, o : o + self.kernel, h : h + self.kernel]
                        )
        out = Tensor(Z, requires_grad=input.requires_grad, operation=self)

        self.parents = (input,)
        input.children.append(out)

        return out

    def backward(self, grad_output: np.array, z):

        (input,) = self.context

        batch_size, out_channels, output_width, output_height = grad_output.shape
        batch_size, in_channels, input_width, input_height = input.shape

        dLdA = np.zeros((batch_size, in_channels, input_width, input_height))

        for b in range(batch_size):
            for c in range(out_channels):
                for o in range(output_width):
                    for h in range(output_height):
                        x, y = np.unravel_index(
                            np.argmax(
                                input.data[
                                    b, c, o : o + self.kernel, h : h + self.kernel
                                ]
                            ),
                            input.data[
                                b, c, o : o + self.kernel, h : h + self.kernel
                            ].shape,
                        )
                        dLdA[b, c, o : o + self.kernel, h : h + self.kernel][
                            x, y
                        ] += grad_output[b, c, o, h]

        if input.requires_grad:
            input.backward(dLdA, z)


class MeanPool2d_stride1(Module):

    def __init__(self, kernel):
        self.kernel = kernel

    def forward(self, input: Tensor):
        self.context = (input,)

        batch_size, in_channels, input_width, input_height = input.shape
        output_width = input_width - self.kernel + 1
        output_height = input_height - self.kernel + 1
        Z = np.zeros((batch_size, in_channels, output_width, output_height))

        for b in range(batch_size):
            for c in range(in_channels):
                for o in range(output_width):
                    for h in range(output_height):
                        Z[b, c, o, h] = np.mean(
                            input.data[b, c, o : o + self.kernel, h : h + self.kernel]
                        )
        out = Tensor(Z, requires_grad=input.requires_grad, operation=self)
        self.parents = (input,)
        input.children.append(out)

        return out

    def backward(self, grad_out: np.array, z):

        (input,) = self.context

        batch_size, out_channels, output_width, output_height = grad_out.shape
        batch_size, in_channels, input_width, input_height = input.shape

        dLdA = np.zeros((batch_size, in_channels, input_width, input_height))

        for b in range(batch_size):
            for c in range(out_channels):
                for o in range(output_width):
                    for h in range(output_height):
                        dLdA[
                            b, c, o : o + self.kernel, h : h + self.kernel
                        ] += grad_out[b, c, o, h] / (self.kernel**2)

        if input.requires_grad:
            input.backward(dLdA, z)


class MaxPool2d(Module):

    def __init__(self, kernel, stride):
        self.kernel = kernel
        self.stride = stride

        # Create an instance of MaxPool2d_stride1
        self.maxpool2d_stride1 = MaxPool2d_stride1(kernel)  # TODO
        self.downsample2d = Downsample2d(stride)  # TODO

    def forward(self, input: Tensor):

        pool = self.maxpool2d_stride1(input)

        out = self.downsample2d(pool)
        return out


class MeanPool2d(Module):

    def __init__(self, kernel, stride):
        self.kernel = kernel
        self.stride = stride

        # Create an instance of MaxPool2d_stride1
        self.meanpool2d_stride1 = MeanPool2d_stride1(kernel)  # TODO
        self.downsample2d = Downsample2d(stride)  # TODO

    def forward(self, input: Tensor):
        pooled_A = self.meanpool2d_stride1(input)

        out = self.downsample2d(pooled_A)

        return out
