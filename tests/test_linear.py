import nebtorch
from nebtorch import nn as nebtorch_nn
import torch
from torch import nn
import numpy as np


def test_linear():
    # Arrange
    linear = nebtorch_nn.Linear(in_features=10, out_features=5, bias=True)
    torch_linear = nn.Linear(in_features=10, out_features=5, bias=True)

    weight_value = np.random.randn(5, 10).astype(np.float32)
    bias_value = np.random.randn(5).astype(np.float32)

    linear.W.data = weight_value
    linear.b.data = bias_value

    torch_linear.weight.data.copy_(torch.tensor(weight_value))
    torch_linear.bias.data.copy_(torch.tensor(bias_value))

    data = np.random.randn(32, 10).astype(np.float32)

    # Act
    torch_out = torch_linear(torch.from_numpy(data))
    out = linear(nebtorch.tensor(data))

    # Assert
    assert torch.allclose(torch.tensor(out.data), torch_out, atol=1e-6)

    # Act
    out.backward()
    torch_out.backward(torch.ones_like(torch_out))

    # Assert
    assert torch.allclose(
        torch.tensor(linear.W.grad), torch_linear.weight.grad, atol=1e-6
    )
    assert torch.allclose(
        torch.tensor(linear.b.grad), torch_linear.bias.grad, atol=1e-6
    )
