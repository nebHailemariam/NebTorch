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
