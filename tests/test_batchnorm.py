import nebtorch
import numpy as np
from torch.nn import BatchNorm1d
import torch


def test_batchnorm():
    # Arrange
    A = np.array([[1.0, 4.0], [7.0, 0.0], [1.0, 0.0], [7.0, 4.0]], dtype=np.float32)
    batch_norm_1d = BatchNorm1d(num_features=2, eps=1e-8)
    nebtorch_batch_norm_1d = nebtorch.nn.BatchNorm1d(num_features=2)

    nebtorch_batch_norm_1d.BW.data = batch_norm_1d.weight.data.numpy().reshape(1, -1)
    nebtorch_batch_norm_1d.Bb.data = batch_norm_1d.bias.data.numpy().reshape(1, -1)

    # Act: Eval Forward
    batch_norm_1d.eval()
    nebtorch_batch_norm_1d.eval()

    torch_out_eval = batch_norm_1d(torch.from_numpy(A))
    nebtorch_out_eval = nebtorch_batch_norm_1d(nebtorch.tensor(A))

    # Assert: Eval Forward
    assert torch.allclose(
        torch.tensor(nebtorch_out_eval.data, dtype=torch.float32),
        torch_out_eval,
        atol=1e-5,
    )

    # Act: Train Forward
    batch_norm_1d.train()
    nebtorch_batch_norm_1d.train()

    torch_input = torch.from_numpy(A)
    torch_input.requires_grad = True
    torch_out_train = batch_norm_1d(torch_input)

    nebtorch_input = nebtorch.tensor(A, requires_grad=True)
    nebtorch_out_train = nebtorch_batch_norm_1d(nebtorch_input)

    # Assert: Train Forward
    assert torch.allclose(
        torch.tensor(nebtorch_out_train.data, dtype=torch.float32),
        torch_out_train,
        atol=1e-5,
    )

    # Act: Train Backward
    torch_out_train.sum().backward()
    nebtorch_out_train.sum().backward()

    # Assert: Train Backward
    assert torch.allclose(
        torch.tensor(nebtorch_batch_norm_1d.BW.grad.flatten(), dtype=torch.float32),
        batch_norm_1d.weight.grad,
        atol=1e-5,
    )

    assert torch.allclose(
        torch.tensor(nebtorch_batch_norm_1d.Bb.grad.flatten(), dtype=torch.float32),
        batch_norm_1d.bias.grad,
        atol=1e-5,
    )
