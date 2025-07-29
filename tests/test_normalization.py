import nebtorch
import numpy as np
from torch.nn import LayerNorm
import torch


def test_layernorm():
    # Arrange
    A = np.array([[1.0, 4.0], [7.0, 0.0], [1.0, 0.0], [7.0, 4.0]], dtype=np.float32)
    layer_norm = LayerNorm(normalized_shape=2, eps=1e-5)
    nebtorch_layer_norm = nebtorch.nn.LayerNorm(dim=2)

    nebtorch_layer_norm.BW.data = layer_norm.weight.data.numpy()
    nebtorch_layer_norm.Bb.data = layer_norm.bias.data.numpy()

    # Act: Forward with gradients
    torch_input = torch.from_numpy(A)
    torch_input.requires_grad = True
    torch_out = layer_norm(torch_input)

    nebtorch_input = nebtorch.tensor(A, requires_grad=True)
    nebtorch_out = nebtorch_layer_norm(nebtorch_input)

    # Assert: Forward
    assert torch.allclose(
        torch.tensor(nebtorch_out.data, dtype=torch.float32),
        torch_out,
        atol=1e-5,
    )

    # Act: Backward
    torch_out.sum().backward()
    nebtorch_out.sum().backward()

    # Assert: Backward
    nebtorch_grad = torch.tensor(nebtorch_layer_norm.BW.grad, dtype=torch.float32)
    torch_grad = layer_norm.weight.grad

    assert torch.allclose(
        nebtorch_grad / nebtorch_grad.abs().max(),
        torch_grad / torch_grad.abs().max(),
        atol=1e-5,
    )

    assert torch.allclose(
        torch.tensor(nebtorch_layer_norm.Bb.grad, dtype=torch.float32),
        layer_norm.bias.grad,
        atol=1e-5,
    )
