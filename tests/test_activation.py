import numpy as np
import torch
import nebtorch
from torch.nn import Sigmoid as torch_Sigmoid
from nebtorch.nn import Sigmoid


def test_sigmoid():
    # Arrange
    input_torch = torch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )

    input = nebtorch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    torch_activation = torch_Sigmoid()
    activation = Sigmoid()

    # Act
    out_torch = torch_activation(input_torch)
    out = activation(input)

    # Assert: Forward
    assert input_torch.grad == input.grad
    assert out_torch.shape == out.shape
    assert np.allclose(out_torch.detach().numpy(), out.data, atol=1e-6)

    # Act
    out.backward()
    out_torch.backward(torch.ones_like(out_torch))

    # Assert
    assert np.allclose(input_torch.detach().numpy(), input.data, atol=1e-6)
