import numpy as np
import torch
from torch.nn import Embedding
import nebtorch
from nebtorch.nn import Embedding as NebtorchEmbedding


def test_embedding():
    # Arrange
    input = np.array([[1, 2, 4, 5], [4, 3, 2, 9]])
    embedding = Embedding(num_embeddings=10, embedding_dim=3)
    embedding_nebtorch = NebtorchEmbedding(num_embeddings=10, embedding_dim=3)
    embedding_nebtorch.weights.data = embedding.weight.data.numpy()

    # Act: Forward
    output = embedding(torch.tensor(input))
    output_nebtorch = embedding_nebtorch(nebtorch.tensor(input))

    # Assert: Forward
    assert output.shape == output_nebtorch.shape
    assert np.array_equal(output.data, output_nebtorch.data)

    # Act: Backward
    output.backward(torch.ones_like(output))
    output_nebtorch.backward()

    # Assert: Backward
    assert np.array_equal(embedding.weight.grad, embedding_nebtorch.weights.grad)
