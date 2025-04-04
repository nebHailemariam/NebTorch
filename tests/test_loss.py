import torch
from torch.nn import MSELoss as torch_MSELoss
import nebtorch
from nebtorch.nn import MSELoss
import numpy as np


def test_mse():
    # Arrange
    input_torch = torch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    target_torch = torch.tensor(
        np.array([[0], [10], [300]], dtype=np.float32), requires_grad=True
    )

    input = nebtorch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    target = nebtorch.tensor(
        np.array([[0], [10], [300]], dtype=np.float32), requires_grad=True
    )

    torch_criterion = torch_MSELoss()
    criterion = MSELoss()

    # Assert
    torch_loss = torch_criterion(input_torch, target_torch)
    torch_loss.retain_grad()
    loss = criterion(input, target)

    assert torch_loss.grad == loss.grad
    assert torch_loss.item() == loss.data.item()

    # Act: Backward
    loss.backward()
    torch_loss.backward(torch.ones_like(torch_loss))

    # Assert
    assert input_torch.grad.tolist() == input.grad.tolist()
