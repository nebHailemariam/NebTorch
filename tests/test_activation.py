import numpy as np
import torch
import nebtorch
from torch.nn import (
    GELU as torch_GELU,
    ReLU as torch_ReLU,
    Softmax as torch_Softmax,
    Sigmoid as torch_Sigmoid,
    Tanh as torch_Tanh,
)
from nebtorch.nn import (
    GELU,
    ReLU,
    Softmax,
    Sigmoid,
    Tanh,
    MultiheadAttention as MultiheadAttention_neb_troch,
)
from torch.nn import MultiheadAttention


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


def test_tanh():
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
    torch_activation = torch_Tanh()
    activation = Tanh()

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


def test_softmax():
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
    torch_activation = torch_Softmax(dim=1)
    activation = Softmax(dim=1)

    # Act
    out_torch = torch_activation(input_torch)
    out = activation(input)

    # Assert: Forward
    assert input_torch.grad == input.grad
    assert out_torch.shape == out.shape
    assert np.allclose(out_torch.detach().numpy(), out.data, atol=1e-6)

    #  Act
    out.backward()
    out_torch.backward(torch.ones_like(out_torch))

    # Assert
    assert np.allclose(input_torch.detach().numpy(), input.data, atol=1e-6)


def test_relu():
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
    torch_activation = torch_ReLU()
    activation = ReLU()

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


def test_gelu():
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
    torch_activation = torch_GELU()
    activation = GELU()

    # Act
    out_torch = torch_activation(input_torch)
    out = activation(input)

    # Assert: Forward
    assert input_torch.grad == input.grad
    assert out_torch.shape == out.shape
    assert np.allclose(out_torch.detach().numpy(), out.data, atol=1e-6)

    # # Act
    out.backward()
    out_torch.backward(torch.ones_like(out_torch))

    # Assert: Backward
    assert np.allclose(input_torch.detach().numpy(), input.data, atol=1e-6)


def test_multihead_attention():
    # Arrange
    embed_dim = 4
    num_heads = 2

    x = nebtorch.tensor(
        np.array([[[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]], dtype=np.float32),
        requires_grad=True,
    )

    attention = MultiheadAttention_neb_troch(embed_dim, num_heads)

    # Set weights and biases
    weights = np.eye(4, dtype=np.float32)
    attention.weight_query.W.data = weights
    attention.weight_key.W.data = weights
    attention.weight_value.W.data = weights

    attention.weight_query.b.data = np.zeros(embed_dim, dtype=np.float32)
    attention.weight_key.b.data = np.zeros(embed_dim, dtype=np.float32)
    attention.weight_value.b.data = np.zeros(embed_dim, dtype=np.float32)

    # Act: Forward
    output, attn_weights = attention(x, x, x)

    # Assert: Forward
    expected_weights = np.array(
        [
            [
                [[0.8044297, 0.19557032], [0.5, 0.5]],
                [[0.5, 0.5], [0.19557032, 0.8044297]],
            ]
        ],
        dtype=np.float32,
    )

    expected_output = np.array(
        [[[0.8044297, 0.8044297, 0.5, 0.5], [0.5, 0.5, 0.8044297, 0.8044297]]],
        dtype=np.float32,
    )

    assert output.shape == (1, 2, 4)
    assert attn_weights.shape == (1, 2, 2, 2)
    assert np.allclose(attn_weights.data, expected_weights, atol=1e-6)
    assert np.allclose(output.data, expected_output, atol=1e-6)

    # Act: Backward - Testing the main output backward pass
    output.backward()

    # Assert: Backward - Check that gradients were computed correctly
    expected_x_grad = np.array(
        [
            [
                [
                    1.3044297695159912,
                    1.3044297695159912,
                    0.6955703496932983,
                    0.6955703496932983,
                ],
                [
                    0.6955703496932983,
                    0.6955703496932983,
                    1.3044297695159912,
                    1.3044297695159912,
                ],
            ]
        ],
        dtype=np.float32,
    )

    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert np.allclose(x.grad.data, expected_x_grad, atol=1e-6)
