import pytest
import nebtorch
import numpy as np
import torch


def test_add():
    # Arrange
    w_torch = torch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    b_torch = torch.tensor(
        np.array([[1], [1], [1]], dtype=np.float32), requires_grad=True
    )
    y_torch = w_torch + b_torch

    # Act: Forward
    w = nebtorch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    b = nebtorch.tensor(np.array([[1], [1], [1]], dtype=np.float32), requires_grad=True)
    y = w + b

    # Assert
    assert w_torch.grad == w.grad
    assert b_torch.grad == b.grad
    assert y_torch.tolist() == y.data.tolist()

    # Act: Backward
    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # Assert
    assert w_torch.grad.tolist() == w.grad.tolist()
    assert b_torch.grad.tolist() == b.grad.tolist()


def test_sub():
    # Arrange
    w_torch = torch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    b_torch = torch.tensor(
        np.array([[1], [1], [1]], dtype=np.float32), requires_grad=True
    )
    y_torch = w_torch - b_torch

    # Act: Forward
    w = nebtorch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    b = nebtorch.tensor(np.array([[1], [1], [1]], dtype=np.float32), requires_grad=True)
    y = w - b

    # Assert
    assert w_torch.grad == w.grad
    assert b_torch.grad == b.grad
    assert y_torch.tolist() == y.data.tolist()

    # Act: Backward
    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # Assert
    assert w_torch.grad.tolist() == w.grad.tolist()
    assert b_torch.grad.tolist() == b.grad.tolist()


def test_neg():
    # Arrange
    input_torch = torch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    input = nebtorch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    # Act: Forward
    neg_input_torch = -input_torch
    neg_input = -input

    # Assert
    assert input_torch.grad == input.grad
    assert neg_input_torch.tolist() == neg_input.data.tolist()

    # Act: Backward
    neg_input.backward()
    neg_input_torch.backward(torch.ones_like(neg_input_torch))

    # Assert
    assert input_torch.grad.tolist() == input.grad.tolist()


def test_mul():
    # Arrange
    w_torch = torch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    b_torch = torch.tensor(
        np.array([[2], [3], [-4]], dtype=np.float32), requires_grad=True
    )
    y_torch = w_torch * b_torch

    # Act: Forward
    w = nebtorch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    b = nebtorch.tensor(
        np.array([[2], [3], [-4]], dtype=np.float32), requires_grad=True
    )
    y = w * b

    # Assert
    assert w_torch.grad == w.grad
    assert b_torch.grad == b.grad
    assert y_torch.tolist() == y.data.tolist()

    # Act: Backward
    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # Assert
    assert w_torch.grad.tolist() == w.grad.tolist()
    assert b_torch.grad.tolist() == b.grad.tolist()


def test_div():
    # Arrange
    w_torch = torch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    b_torch = torch.tensor(
        np.array([[2], [3], [-4]], dtype=np.float32), requires_grad=True
    )
    y_torch = w_torch / b_torch

    # Act: Forward
    w = nebtorch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    b = nebtorch.tensor(
        np.array([[2], [3], [-4]], dtype=np.float32), requires_grad=True
    )
    y = w / b

    # Assert
    assert w_torch.grad == w.grad
    assert b_torch.grad == b.grad
    assert y_torch.tolist() == y.data.tolist()

    # Act: Backward
    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # Assert
    assert [
        pytest.approx(sublist, rel=1e-6) for sublist in w_torch.grad.tolist()
    ] == w.grad.tolist()
    assert [
        pytest.approx(sublist, rel=1e-6) for sublist in b_torch.grad.tolist()
    ] == b.grad.tolist()


def test_transpose():
    # Arrange
    x_torch = torch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y_torch = x_torch.T

    # Act: Forward
    x = nebtorch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y = x.T

    # # Assert
    assert x_torch.grad == x.grad
    assert y_torch.tolist() == y.data.tolist()

    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # Assert
    assert x_torch.grad.tolist() == x.grad.tolist()


def test_transpose_with_axis():
    # Arrange
    x_torch = torch.tensor(
        np.array(
            [
                [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
                [[13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]],
            ],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y_torch = x_torch.transpose(2, 0)

    # Act: Forward
    x = nebtorch.tensor(
        np.array(
            [
                [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
                [[13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]],
            ],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y = x.transpose((2, 1, 0))

    # Assert: Forward
    assert x_torch.grad == x.grad
    assert y_torch.tolist() == y.data.tolist()
    # Act: Backward
    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # Assert: Backward
    assert x_torch.grad.tolist() == x.grad.tolist()


def test_reshpae():
    # Arrange
    x_torch = torch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y_torch = x_torch.reshape((1, 3, 5, 1))

    # Act: Forward
    x = nebtorch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y = x.reshape((1, 3, 5, 1))

    # # Assert
    assert x_torch.grad == x.grad
    assert y_torch.tolist() == y.data.tolist()

    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # Assert
    assert x_torch.grad.tolist() == x.grad.tolist()


def test_matmul():
    # Arrange
    w_torch = torch.tensor(
        np.array([[10, 30, 40], [20, 40, 60], [30, 50, 70]], dtype=np.float32),
        requires_grad=True,
    )
    x_torch = torch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y_torch = w_torch @ x_torch.T

    # Act: Forward
    w = nebtorch.tensor(
        np.array([[10, 30, 40], [20, 40, 60], [30, 50, 70]], dtype=np.float32),
        requires_grad=True,
    )
    x = nebtorch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y = w @ x.T

    # Assert
    assert w_torch.grad == w.grad
    assert x_torch.grad == x.grad
    assert y_torch.tolist() == y.data.tolist()

    # Act: Backward
    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # Assert
    assert [
        pytest.approx(sublist, rel=1e-6) for sublist in w_torch.grad.tolist()
    ] == w.grad.tolist()
    assert [
        pytest.approx(sublist, rel=1e-6) for sublist in x_torch.grad.tolist()
    ] == x.grad.tolist()


def test_log():
    # Arrange
    x_torch = torch.tensor(
        np.array(
            [[2, 3, 4], [1, 1, 2], [10, 4, 5], [1, 10, 2], [3, 1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y_torch = x_torch.log()

    # Act: Forward
    x = nebtorch.tensor(
        np.array(
            [[2, 3, 4], [1, 1, 2], [10, 4, 5], [1, 10, 2], [3, 1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y = x.log()

    # # Assert
    assert x_torch.grad == x.grad
    assert [
        pytest.approx(sublist, rel=1e-6) for sublist in y_torch.tolist()
    ] == y.data.tolist()

    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # # Assert
    assert x_torch.grad.tolist() == x.grad.tolist()


def test_exp():
    # Arrange
    x_torch = torch.tensor(
        np.array(
            [[2, 3, 4], [1, 1, 2], [10, 4, 5], [1, 10, 2], [3, 1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y_torch = x_torch.exp()

    # Act: Forward
    x = nebtorch.tensor(
        np.array(
            [[2, 3, 4], [1, 1, 2], [10, 4, 5], [1, 10, 2], [3, 1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    y = x.exp()

    # # Assert
    assert x_torch.grad == x.grad
    assert [
        pytest.approx(sublist, rel=1e-6) for sublist in y_torch.tolist()
    ] == y.data.tolist()

    y.backward()
    y_torch.backward(torch.ones_like(y_torch))

    # # Assert
    assert [
        pytest.approx(sublist, rel=1e-6) for sublist in x_torch.grad.tolist()
    ] == x.grad.tolist()


def test_pow():
    # Arrange
    w_torch = torch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    y_torch = w_torch**5

    # Act: Forward
    w = nebtorch.tensor(
        np.array([[10], [20], [30]], dtype=np.float32), requires_grad=True
    )
    y = w**5

    # Assert
    assert w_torch.grad == w.grad
    assert y_torch.tolist() == y.data.tolist()

    # Act: Backward
    y_torch.retain_grad()
    y_torch.backward(torch.ones_like(y_torch))

    y.backward()

    # # Assert
    assert [
        pytest.approx(sublist, rel=1e-6) for sublist in y_torch.grad.tolist()
    ] == y.grad.tolist()


def test_mean():
    # Arrange
    x_torch = torch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    out_torch = x_torch.mean(axis=None, keepdim=True)

    # Act: Forward
    x = nebtorch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    out = x.mean(axis=None, keepdims=True)

    # Assert: Forward
    assert x_torch.grad == x.grad
    assert out_torch.tolist() == out.data.tolist()

    # Act: Backward
    out.backward()
    out_torch.backward(torch.ones_like(out_torch))

    # Assert: Backward
    assert x_torch.grad.tolist() == x.grad.tolist()


def test_variance():
    # Arrange
    x = torch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    out = x.var(dim=None, keepdim=True)

    # Act: Forward
    x_nebtorch = nebtorch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    out_nebtorch = x_nebtorch.var(dim=None, keepdims=True)

    # Assert: Forward
    assert x.grad == x_nebtorch.grad
    assert torch.allclose(out.data, torch.tensor(out_nebtorch.data), atol=1e-6)

    # Act: Backward
    out_nebtorch.backward()
    out.backward(torch.ones_like(out))

    # Assert: Backward
    assert torch.allclose(x.grad, torch.tensor(x_nebtorch.grad), atol=1e-6)


def test_sum():
    # Arrange
    x_torch = torch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    out_torch = x_torch.sum(axis=None, keepdim=True)

    # Act: Forward
    x = nebtorch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    out = x.sum(axis=None, keepdims=True)

    # # Assert
    assert x_torch.grad == x.grad
    assert out_torch.tolist() == out.data.tolist()

    # Act
    out.backward()
    out_torch.backward(torch.ones_like(out_torch))

    # # Assert
    assert x_torch.grad.tolist() == x.grad.tolist()


def test_max():
    # Arrange
    x = torch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )
    x_nebtorch = nebtorch.tensor(
        np.array(
            [[2, 3, -4], [1, -1, 2], [0, 4, 5], [1, 0, -2], [-3, -1, 1]],
            dtype=np.float32,
        ),
        requires_grad=True,
    )

    # Act: Forward
    out = x.max(dim=0, keepdim=True)
    out_nebtorch = x_nebtorch.max(dim=0, keepdims=True)

    # Assert: Forward
    assert x_nebtorch.grad == x.grad
    assert torch.allclose(out.values, torch.tensor(out_nebtorch.data), atol=1e-6)

    # Act: Backward
    out_nebtorch.backward()
    out.values.backward(torch.ones_like(out.values))

    # Assert: Backward
    assert x_nebtorch.grad.tolist()
    assert x_nebtorch.grad.tolist() == x.grad.tolist()


def test_slice():

    # Arrange
    input_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
    key = np.array([0, 2])

    # Act: Forward
    input = torch.tensor(input_data, requires_grad=True)
    output = input[key]
    input_nebtorch = nebtorch.tensor(input_data, requires_grad=True)
    output_nebtorch = input_nebtorch[key]

    # Assert: Forward
    assert output.tolist() == output_nebtorch.data.tolist()

    # Act: Backward
    output_nebtorch.backward()
    output.backward(torch.ones_like(output))

    # Assert: Backward
    assert input.grad.tolist() == input_nebtorch.grad.tolist()
