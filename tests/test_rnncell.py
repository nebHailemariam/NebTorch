import torch
import nebtorch
from nebtorch.nn import RNNCell
from torch.nn import RNNCell as torch_RNNCell
import numpy as np


def test_rnncell():
    # Arrange
    rnncell = RNNCell(input_size=10, hidden_size=5, bias=True)
    torch_rnncell = torch_RNNCell(input_size=10, hidden_size=5, bias=True)

    # Arrange: initialize weights
    weight_ih = np.random.randn(5, 10).astype(np.float32)
    bias_ih = np.random.randn(5).astype(np.float32)

    weight_hh = np.random.randn(5, 5).astype(np.float32)
    bias_hh = np.random.randn(5).astype(np.float32)

    rnncell.W_ih.W = nebtorch.Parameter(weight_ih)
    rnncell.W_ih.b = nebtorch.Parameter(bias_ih)

    rnncell.W_hh.W = nebtorch.Parameter(weight_hh)
    rnncell.W_hh.b = nebtorch.Parameter(bias_hh)

    torch_rnncell.weight_ih.data.copy_(torch.tensor(weight_ih))
    torch_rnncell.bias_ih.data.copy_(torch.tensor(bias_ih))

    torch_rnncell.weight_hh.data.copy_(torch.tensor(weight_hh))
    torch_rnncell.bias_hh.data.copy_(torch.tensor(bias_hh))

    data = np.random.randn(32, 10).astype(np.float32)

    # Act
    torch_out = torch_rnncell(torch.from_numpy(data))
    out = rnncell(nebtorch.tensor(data))

    # Assert
    assert torch_out.shape == out.shape
    assert torch.allclose(
        torch_out, torch.tensor(out.data, dtype=torch.float32), atol=1e-6
    )

    # Act
    out.backward()
    torch_out.backward(torch.ones_like(torch_out))

    # Assert
    assert torch.allclose(
        torch.tensor(rnncell.W_hh.W.grad), torch_rnncell.weight_hh.grad, atol=1e-6
    )
    assert torch.allclose(
        torch.tensor(rnncell.W_hh.b.grad), torch_rnncell.bias_hh.grad, atol=1e-6
    )
    assert torch.allclose(
        torch.tensor(rnncell.W_ih.W.grad), torch_rnncell.weight_ih.grad, atol=1e-6
    )
    assert torch.allclose(
        torch.tensor(rnncell.W_ih.b.grad), torch_rnncell.bias_ih.grad, atol=1e-6
    )
