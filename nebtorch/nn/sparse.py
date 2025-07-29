from nebtorch.tensor import Tensor
from nebtorch.tensor import Parameter
from .module import Module
import numpy as np


class Embedding(Module):

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()

        self.weights = Parameter(
            np.random.uniform(
                -np.sqrt(1 / num_embeddings),
                np.sqrt(1 / num_embeddings),
                size=(num_embeddings, embedding_dim),
            ),
        )

    def forward(self, input: Tensor):
        return self.weights[input.data]
