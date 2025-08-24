import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
import sys
import os
from nebtorch import tensor

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from nebtorch.nn.conv import Conv1d_stride1


def test_conv1d_stride1_correctness():
    """Test Conv1d_stride1 forward and backward passes against PyTorch"""

    rint = np.random.randint
    in_c, out_c = rint(5, 15), rint(5, 15)
    kernel, stride = rint(1, 10), 1
    batch, width = rint(1, 4), rint(20, 300)

    # Create Conv1d_stride1 instance
    net = Conv1d_stride1(in_c, out_c, kernel)

    # Set weights manually to match PyTorch
    weight_data = np.random.normal(0, 1.0, (out_c, in_c, kernel))
    bias_data = np.ones(out_c)
    net.W.data = weight_data
    net.b.data = bias_data

    # Create PyTorch model with same weights
    model = nn.Conv1d(in_c, out_c, kernel, stride)
    model.weight = nn.Parameter(torch.tensor(net.W.data, dtype=torch.float32))
    model.bias = nn.Parameter(torch.tensor(net.b.data, dtype=torch.float32))

    # Generate test data
    x = np.random.randn(batch, in_c, width).astype(np.float32)

    # PyTorch forward and backward
    x1 = Variable(torch.tensor(x), requires_grad=True)
    y1 = model(x1)
    torch_y = y1.detach().numpy()
    b, c, w = y1.shape
    delta = np.random.randn(b, c, w).astype(np.float32)
    y1.backward(torch.tensor(delta))

    # Test forward pass
    x_tensor = tensor(x, requires_grad=True)
    y = net.forward(x_tensor)
    test_y = y.data if hasattr(y, "data") else y

    # Forward pass assertions
    assert (
        test_y.shape == torch_y.shape
    ), f"Forward output shape mismatch: {test_y.shape} vs {torch_y.shape}"
    assert np.allclose(
        test_y, torch_y, rtol=1e-3, atol=1e-5
    ), "Forward pass values don't match PyTorch"

    # Test backward pass
    # Initialize gradients to zero
    net.W.grad = np.zeros_like(net.W.data)
    net.b.grad = np.zeros_like(net.b.data)

    # Call backward on the output tensor
    y.backward(delta)

    # Get input gradients
    dx = x_tensor.grad
    assert dx is not None, "Backward doesn't compute input gradients (dLdA)"

    # Backward pass assertions
    assert (
        dx.shape == x.shape
    ), f"Input gradient shape mismatch: {dx.shape} vs {x.shape}"
    assert (
        net.W.grad.shape == model.weight.grad.detach().numpy().shape
    ), "Weight gradient shape mismatch"
    assert (
        net.b.grad.shape == model.bias.grad.detach().numpy().shape
    ), "Bias gradient shape mismatch"

    # Compare gradients with PyTorch
    dx1 = x1.grad.detach().numpy()
    assert np.allclose(
        dx, dx1, rtol=1e-3, atol=1e-5
    ), "Input gradients don't match PyTorch"

    torch_dW = model.weight.grad.detach().numpy()
    assert np.allclose(
        net.W.grad, torch_dW, rtol=1e-3, atol=1e-5
    ), "Weight gradients don't match PyTorch"

    torch_db = model.bias.grad.detach().numpy()
    assert np.allclose(
        net.b.grad, torch_db, rtol=1e-3, atol=1e-5
    ), "Bias gradients don't match PyTorch"


def test_cnn_correctness_conv1d_stride1():
    """Run multiple tests of Conv1d_stride1 correctness"""
    print("---Conv1d_stride1 Forward and Backward Tests---")

    for i in range(15):
        try:
            test_conv1d_stride1_correctness()
        except AssertionError as e:
            print(f"Test {i+1} failed: {e}")
            raise

    print("All Conv1d_stride1 tests passed!")
    print("-" * 20)
