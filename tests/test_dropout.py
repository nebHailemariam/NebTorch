import nebtorch
import numpy as np
from torch.nn import Dropout
import torch


def test_dropout():
    # Arrange
    A = np.array([[1.0, 4.0], [7.0, 0.0], [1.0, 0.0], [7.0, 4.0]], dtype=np.float32)
    dropout = Dropout(p=0.5)
    nebtorch_dropout = nebtorch.nn.Dropout(p=0.5)

    # Act: Forward with gradients
    torch_input = torch.from_numpy(A)
    torch_input.requires_grad = True
    torch_out = dropout(torch_input)

    nebtorch_input = nebtorch.tensor(A, requires_grad=True)
    nebtorch_out = nebtorch_dropout(nebtorch_input)

    # Assert: Forward
    assert nebtorch_out.data.shape == torch_out.shape

    # Check that dropout is working
    zeros = np.sum(nebtorch_out.data == 0)
    assert zeros > 0 and zeros < nebtorch_out.data.size

    # Act: Backward
    torch_out.sum().backward()
    nebtorch_out.sum().backward()

    # Assert: Backward
    assert nebtorch_input.grad.shape == A.shape

    # Act: Eval mode
    dropout.eval()
    nebtorch_dropout.eval()

    torch_out_eval = dropout(torch.from_numpy(A))
    nebtorch_out_eval = nebtorch_dropout(nebtorch.tensor(A))

    # Assert: Eval mode
    assert torch.allclose(
        torch.tensor(nebtorch_out_eval.data, dtype=torch.float32),
        torch_out_eval,
        atol=1e-5,
    )
