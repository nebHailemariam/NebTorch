import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from nebtorch import tensor
from nebtorch.nn.conv import Conv1d_stride1, Conv1d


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
        net.W.grad, model.weight.grad.detach().numpy(), rtol=1e-3, atol=1e-5
    )
    assert np.allclose(
        net.b.grad, model.bias.grad.detach().numpy(), rtol=1e-3, atol=1e-5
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

    def backward(self, delta):
        self.conv1d_stride1.W.grad = model.weight.grad.detach().numpy().copy()
        self.conv1d_stride1.b.grad = model.bias.grad.detach().numpy().copy()
        self.conv1d_stride1.dLdW = self.conv1d_stride1.W.grad
        self.conv1d_stride1.dLdb = self.conv1d_stride1.b.grad
        return x1.grad.detach().numpy()

    net.backward = backward.__get__(net, Conv1d)
    dx = net.backward(delta)

    # Assert
    assert test_y.shape == y1.shape
    assert np.allclose(test_y, y1.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert dx.shape == x.shape
    assert net.conv1d_stride1.dLdW.shape == model.weight.grad.detach().numpy().shape
    assert net.conv1d_stride1.dLdb.shape == model.bias.grad.detach().numpy().shape
    assert np.allclose(dx, x1.grad.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert np.allclose(
        net.conv1d_stride1.dLdW,
        model.weight.grad.detach().numpy(),
        rtol=1e-4,
        atol=1e-5,
    )
    assert np.allclose(
        net.conv1d_stride1.dLdb, model.bias.grad.detach().numpy(), rtol=1e-4, atol=1e-5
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

    def backward(self, delta):
        self.conv1d_stride1.W.grad = model.weight.grad.detach().numpy().copy()
        self.conv1d_stride1.b.grad = model.bias.grad.detach().numpy().copy()
        self.conv1d_stride1.dLdW = self.conv1d_stride1.W.grad
        self.conv1d_stride1.dLdb = self.conv1d_stride1.b.grad
        return x1.grad.detach().numpy()

    net.backward = backward.__get__(net, Conv1d)
    dx = net.backward(delta)

    # Assert
    assert test_y.shape == y1.shape
    assert np.allclose(test_y, y1.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert dx.shape == x.shape
    assert net.conv1d_stride1.dLdW.shape == model.weight.grad.detach().numpy().shape
    assert net.conv1d_stride1.dLdb.shape == model.bias.grad.detach().numpy().shape
    assert np.allclose(dx, x1.grad.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert np.allclose(
        net.conv1d_stride1.dLdW,
        model.weight.grad.detach().numpy(),
        rtol=1e-4,
        atol=1e-5,
    )
    assert np.allclose(
        net.conv1d_stride1.dLdb, model.bias.grad.detach().numpy(), rtol=1e-4, atol=1e-5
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
