import torch
from torch.nn import (
    CrossEntropyLoss as torch_CrossEntropyLoss,
    MSELoss as torch_MSELoss,
)
import nebtorch
from nebtorch.nn import CrossEntropyLoss, MSELoss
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


def test_crossentropy():
    # Arrange
    input_torch = torch.tensor(
        np.array([[10, 1, -1], [1, 3, 1], [3, 4, 5]], dtype=np.float32),
        requires_grad=True,
    )
    target_torch = torch.tensor(
        np.array([1, 2, 2], dtype=np.float32), requires_grad=False
    ).type(torch.LongTensor)

    input = nebtorch.tensor(
        np.array([[10, 1, -1], [1, 3, 1], [3, 4, 5]], dtype=np.float32),
        requires_grad=True,
    )
    target = nebtorch.tensor(np.array([1, 2, 2], dtype=np.int32), requires_grad=False)

    torch_criterion = torch_CrossEntropyLoss()
    criterion = CrossEntropyLoss()

    # # Assert
    torch_loss = torch_criterion(input_torch, target_torch)
    torch_loss.retain_grad()
    loss = criterion(input, target)

    assert torch_loss.grad == loss.grad
    assert abs(torch_loss.item() - loss.data.item()) < 1e-6

    # Act: Backward
    torch_loss.backward(torch.ones_like(torch_loss))
    loss.backward()

    # # Assert
    assert torch.allclose(input_torch.grad, torch.tensor(input.grad), atol=1e-6)
