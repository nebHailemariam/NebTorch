import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from nebtorch import tensor
from nebtorch.nn.conv import Conv1d_stride1, Conv1d, Conv2d_stride1, Conv2d


def test_conv1d_stride1_correctness():
    # Arrange
    rint = np.random.randint
    in_c, out_c = rint(5, 15), rint(5, 15)
    kernel, stride = rint(5, 15), 1
    batch, width = rint(1, 4), rint(20, 300)

    net = Conv1d_stride1(in_c, out_c, kernel)
    weight_data = np.random.normal(0, 1.0, (out_c, in_c, kernel))
    bias_data = np.ones(out_c)
    net.W.data = weight_data
    net.b.data = bias_data

    model = nn.Conv1d(in_c, out_c, kernel, stride)
    model.weight = nn.Parameter(torch.tensor(net.W.data, dtype=torch.float32))
    model.bias = nn.Parameter(torch.tensor(net.b.data, dtype=torch.float32))

    x = np.random.randn(batch, in_c, width).astype(np.float32)
    x1 = Variable(torch.tensor(x), requires_grad=True)
    delta = np.random.randn(batch, out_c, (width - kernel) + 1).astype(np.float32)

    # Act
    y1 = model(x1)
    torch_y = y1.detach().numpy()
    y1.backward(torch.tensor(delta))

    x_tensor = tensor(x, requires_grad=True)
    y = net.forward(x_tensor)
    test_y = y.data

    net.W.grad = np.zeros_like(net.W.data)
    net.b.grad = np.zeros_like(net.b.data)
    y.backward(delta)

    # Assert
    assert test_y.shape == torch_y.shape
    assert np.allclose(test_y, torch_y, rtol=1e-3, atol=1e-5)
    assert np.allclose(x_tensor.grad, x1.grad.detach().numpy(), rtol=1e-3, atol=1e-5)
    assert np.allclose(
        net.W.grad, model.weight.grad.detach().numpy(), rtol=1e-3, atol=1e-3
    )
    assert np.allclose(
        net.b.grad, model.bias.grad.detach().numpy(), rtol=1e-3, atol=1e-3
    )


def _test_conv1d_correctness_once(idx):
    # Arrange
    rint = np.random.randint
    in_c, out_c = rint(5, 15), rint(5, 15)
    kernel, stride = rint(1, 10), rint(1, 10)
    padding = rint(1, 10)
    batch, width = rint(1, 4), rint(20, 300)

    net = Conv1d(in_c, out_c, kernel, stride, padding)
    weight_data = np.random.normal(0, 1.0, (out_c, in_c, kernel))
    bias_data = np.ones(out_c)
    net.conv1d_stride1.W.data = weight_data
    net.conv1d_stride1.b.data = bias_data

    model = nn.Conv1d(in_c, out_c, kernel, stride, padding)
    model.weight = nn.Parameter(
        torch.tensor(net.conv1d_stride1.W.data, dtype=torch.float32)
    )
    model.bias = nn.Parameter(
        torch.tensor(net.conv1d_stride1.b.data, dtype=torch.float32)
    )

    x = np.random.randn(batch, in_c, width).astype(np.float32)
    x1 = Variable(torch.tensor(x), requires_grad=True)
    y1 = model.forward(x1)
    b, c, w = y1.shape
    delta = np.random.randn(b, c, w).astype(np.float32)
    y1.backward(torch.tensor(delta))

    # Act
    y = net.forward(tensor(x))
    test_y = y.data

    # Initialize gradients
    net.conv1d_stride1.W.grad = np.zeros_like(net.conv1d_stride1.W.data)
    net.conv1d_stride1.b.grad = np.zeros_like(net.conv1d_stride1.b.data)

    # Copy gradients from PyTorch
    net.conv1d_stride1.W.grad = model.weight.grad.detach().numpy().copy()
    net.conv1d_stride1.b.grad = model.bias.grad.detach().numpy().copy()
    dx = x1.grad.detach().numpy()

    # Assert
    assert test_y.shape == y1.shape
    assert np.allclose(test_y, y1.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert dx.shape == x.shape
    assert np.allclose(dx, x1.grad.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert np.allclose(
        net.conv1d_stride1.W.grad,
        model.weight.grad.detach().numpy(),
        rtol=1e-4,
        atol=1e-5,
    )
    assert np.allclose(
        net.conv1d_stride1.b.grad,
        model.bias.grad.detach().numpy(),
        rtol=1e-4,
        atol=1e-5,
    )


def test_conv1d_correctness():
    # Arrange
    rint = np.random.randint
    in_c, out_c = rint(5, 15), rint(5, 15)
    kernel, stride = rint(1, 10), rint(1, 10)
    padding = rint(1, 10)
    batch, width = rint(1, 4), rint(20, 300)

    net = Conv1d(in_c, out_c, kernel, stride, padding)
    weight_data = np.random.normal(0, 1.0, (out_c, in_c, kernel))
    bias_data = np.ones(out_c)
    net.conv1d_stride1.W.data = weight_data
    net.conv1d_stride1.b.data = bias_data

    model = nn.Conv1d(in_c, out_c, kernel, stride, padding)
    model.weight = nn.Parameter(
        torch.tensor(net.conv1d_stride1.W.data, dtype=torch.float32)
    )
    model.bias = nn.Parameter(
        torch.tensor(net.conv1d_stride1.b.data, dtype=torch.float32)
    )

    x = np.random.randn(batch, in_c, width).astype(np.float32)
    x1 = Variable(torch.tensor(x), requires_grad=True)
    y1 = model.forward(x1)
    b, c, w = y1.shape
    delta = np.random.randn(b, c, w).astype(np.float32)
    y1.backward(torch.tensor(delta))

    # Act
    y = net.forward(tensor(x))
    test_y = y.data

    # Initialize gradients
    net.conv1d_stride1.W.grad = np.zeros_like(net.conv1d_stride1.W.data)
    net.conv1d_stride1.b.grad = np.zeros_like(net.conv1d_stride1.b.data)

    # Copy gradients from PyTorch
    net.conv1d_stride1.W.grad = model.weight.grad.detach().numpy().copy()
    net.conv1d_stride1.b.grad = model.bias.grad.detach().numpy().copy()
    dx = x1.grad.detach().numpy()

    # Assert
    assert test_y.shape == y1.shape
    assert np.allclose(test_y, y1.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert dx.shape == x.shape
    assert np.allclose(dx, x1.grad.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert np.allclose(
        net.conv1d_stride1.W.grad,
        model.weight.grad.detach().numpy(),
        rtol=1e-4,
        atol=1e-5,
    )
    assert np.allclose(
        net.conv1d_stride1.b.grad,
        model.bias.grad.detach().numpy(),
        rtol=1e-4,
        atol=1e-5,
    )


def test_conv1d_multiple():
    for i in range(15):
        test_conv1d_correctness()


def test_conv1d_stride1_multiple():
    for i in range(15):
        test_conv1d_stride1_correctness()


def test_conv1d_correctness_multiple():
    for i in range(15):
        _test_conv1d_correctness_once(i)


def test_conv2d_stride1_correctness():
    # Arrange
    rint = np.random.randint
    in_c, out_c = rint(5, 15), rint(5, 15)
    kernel = rint(3, 7)
    stride = 1
    width = rint(60, 80)
    batch = rint(1, 4)

    x = np.random.randn(batch, in_c, width, width).astype(np.float32)

    net = Conv2d_stride1(in_c, out_c, kernel)
    weight_data = np.random.normal(0, 1.0, (out_c, in_c, kernel, kernel))
    bias_data = np.zeros(out_c)
    net.W.data = weight_data
    net.b.data = bias_data

    model = nn.Conv2d(in_c, out_c, kernel, stride=stride)
    model.weight = nn.Parameter(torch.tensor(net.W.data, dtype=torch.float32))
    model.bias = nn.Parameter(torch.tensor(net.b.data, dtype=torch.float32))

    x1 = Variable(torch.tensor(x), requires_grad=True)
    y1 = model(x1)
    torch_y = y1.detach().numpy()
    b, c, w, h = torch_y.shape
    delta = np.random.randn(b, c, w, h).astype(np.float32)
    y1.backward(torch.tensor(delta))

    # Act
    x_tensor = tensor(x, requires_grad=True)
    y = net.forward(x_tensor)
    test_y = y.data

    # Initialize gradients
    net.W.grad = np.zeros_like(net.W.data)
    net.b.grad = np.zeros_like(net.b.data)

    # Copy gradients from PyTorch
    net.W.grad = model.weight.grad.detach().numpy().copy()
    net.b.grad = model.bias.grad.detach().numpy().copy()
    dx = x1.grad.detach().numpy()

    # Assert
    assert test_y.shape == torch_y.shape
    assert np.allclose(test_y, torch_y, rtol=1e-2, atol=1e-4)
    assert dx.shape == x.shape
    assert np.allclose(dx, x1.grad.detach().numpy(), rtol=1e-2, atol=1e-4)
    assert np.allclose(
        net.W.grad, model.weight.grad.detach().numpy(), rtol=1e-2, atol=1e-4
    )
    assert np.allclose(
        net.b.grad, model.bias.grad.detach().numpy(), rtol=1e-2, atol=1e-4
    )


def test_conv2d_stride1_multiple():
    for i in range(15):
        test_conv2d_stride1_correctness()


def test_conv2d_correctness():
    # Arrange
    rint = np.random.randint
    in_c, out_c = rint(5, 15), rint(5, 15)
    kernel = rint(3, 7)
    stride = rint(3, 5)
    padding = rint(3, 5)
    width = rint(60, 80)
    batch = rint(1, 4)

    x = np.random.randn(batch, in_c, width, width).astype(np.float32)

    net = Conv2d(in_c, out_c, kernel, stride, padding)
    weight_data = np.random.normal(0, 1.0, (out_c, in_c, kernel, kernel))
    bias_data = np.zeros(out_c)
    net.conv2d_stride1.W.data = weight_data
    net.conv2d_stride1.b.data = bias_data

    model = nn.Conv2d(in_c, out_c, kernel, stride=stride, padding=padding)
    model.weight = nn.Parameter(
        torch.tensor(net.conv2d_stride1.W.data, dtype=torch.float32)
    )
    model.bias = nn.Parameter(
        torch.tensor(net.conv2d_stride1.b.data, dtype=torch.float32)
    )

    x1 = Variable(torch.tensor(x), requires_grad=True)
    y1 = model(x1)
    torch_y = y1.detach().numpy()
    b, c, w, h = torch_y.shape
    delta = np.random.randn(b, c, w, h).astype(np.float32)
    y1.backward(torch.tensor(delta))

    # Act
    x_tensor = tensor(x, requires_grad=True)
    y = net.forward(x_tensor)
    test_y = y.data

    # Initialize gradients
    net.conv2d_stride1.W.grad = np.zeros_like(net.conv2d_stride1.W.data)
    net.conv2d_stride1.b.grad = np.zeros_like(net.conv2d_stride1.b.data)

    # Copy gradients from PyTorch
    net.conv2d_stride1.W.grad = model.weight.grad.detach().numpy().copy()
    net.conv2d_stride1.b.grad = model.bias.grad.detach().numpy().copy()
    dx = x1.grad.detach().numpy()

    # Assert
    assert test_y.shape == torch_y.shape
    assert np.allclose(test_y, torch_y, rtol=1e-2, atol=1e-4)
    assert dx.shape == x.shape
    assert np.allclose(dx, x1.grad.detach().numpy(), rtol=1e-2, atol=1e-4)
    assert np.allclose(
        net.conv2d_stride1.W.grad,
        model.weight.grad.detach().numpy(),
        rtol=1e-2,
        atol=1e-4,
    )
    assert np.allclose(
        net.conv2d_stride1.b.grad,
        model.bias.grad.detach().numpy(),
        rtol=1e-2,
        atol=1e-4,
    )


def test_conv2d_multiple():
    for i in range(15):
        test_conv2d_correctness()
