import numpy as np
from nebtorch import Module
from nebtorch.nn import Linear, ReLU, MSELoss
from nebtorch import Tensor
import nebtorch
import torch


class MLP(Module):

    def __init__(self, in_features: int):
        super().__init__()

        self.linear_1 = Linear(in_features=in_features, out_features=256)
        self.act = ReLU()
        self.linear_2 = Linear(in_features=256, out_features=1)

    def forward(self, input: Tensor):

        out = self.linear_1(input)
        out = self.act(out)
        logits = self.linear_2(out)
        return logits


class ReferenceMLP(torch.nn.Module):

    def __init__(self, in_features: int):
        super().__init__()

        self.linear_1 = torch.nn.Linear(in_features=in_features, out_features=256)
        self.act = torch.nn.ReLU()
        self.linear_2 = torch.nn.Linear(in_features=256, out_features=1)

    def forward(self, input: torch.Tensor):

        out = self.linear_1(input)
        out = self.act(out)
        logits = self.linear_2(out)
        return logits


def test_sgd():
    # Arrange
    INPUT_FEATURES = 64
    model = MLP(INPUT_FEATURES)
    reference_model = ReferenceMLP(INPUT_FEATURES)

    with torch.no_grad():
        model.linear_1.W.data = reference_model.linear_1.weight.clone().numpy()
        model.linear_1.b.data = reference_model.linear_1.bias.clone().numpy()
        model.linear_2.W.data = reference_model.linear_2.weight.clone().numpy()
        model.linear_2.b.data = reference_model.linear_2.bias.clone().numpy()

    mse = MSELoss()
    mse_reference = torch.nn.MSELoss()

    input_data = nebtorch.ones((10, INPUT_FEATURES))
    input_data_torch = torch.ones((10, INPUT_FEATURES))

    # Act: Forward pass and compute loss
    out = model(input_data)
    out_reference = reference_model(input_data_torch)

    loss = mse(out, out)
    loss = loss.sum()
    loss_reference = mse_reference(out_reference, out_reference)
    loss_reference.sum()

    # Assert
    assert out.shape == out_reference.shape

    # Arrange
    optimizer = nebtorch.optim.SGD(model.parameters(), lr=0.01)
    optimizer_reference = torch.optim.SGD(reference_model.parameters(), lr=0.01)

    # Act: Backward pass
    loss.backward()
    loss_reference.backward()

    # Assert: verify that the loss is the same
    assert loss.data.item() == loss_reference.item()

    # Act: step the SGD optimizer
    optimizer.step()
    optimizer_reference.step()

    # Assert: verify that the weights are the same
    assert np.allclose(
        model.linear_1.W.data, reference_model.linear_1.weight.detach().numpy()
    )

    # Assert: verify that the gradients are the same
    for param, param_reference in zip(model.parameters(), reference_model.parameters()):
        assert np.allclose(param.grad, param_reference.grad)

    # Act: zero the gradients
    optimizer.zero_grad()
    optimizer_reference.zero_grad()

    # Assert: verify that the gradients None
    for param, param_reference in zip(model.parameters(), reference_model.parameters()):
        assert param.grad == param_reference.grad
