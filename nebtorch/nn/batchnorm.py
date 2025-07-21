from nebtorch.nn.module import Module
from nebtorch.nn import Linear, Tensor, Parameter
import numpy as np


class BatchNorm1d(Module):

    def __init__(self, num_features, alpha=0.9):
        super().__init__()

        self.alpha = alpha
        self.eps = 1e-8

        self.BW = Parameter(np.ones((1, num_features)))
        self.Bb = Parameter(np.zeros((1, num_features)))

        self.running_M = np.zeros((1, num_features))
        self.running_V = np.ones((1, num_features))

    def forward(self, Z: Tensor):

        if self.mode == "train":
            self.Z = Z
            self.N = Z.shape[0]
            self.M = Z.mean(axis=0)  # Get the mean by feature
            self.V = Z.var(dim=0, ddof=0)  # Get the variance by feature

            self.NZ = (self.Z - self.M) / (
                self.V + self.eps
            ) ** 0.5  # Get normalized data
            self.BZ = (
                self.BW * self.NZ + self.Bb
            )  # Scale the normalized data by γ and shift it by β

            self.running_M = self.alpha * self.running_M + (1 - self.alpha) * self.M
            self.running_V = self.alpha * self.running_V + (1 - self.alpha) * self.V

        else:
            self.Z = Z
            self.NZ = (self.Z - self.running_M) / (self.running_V + self.eps) ** 0.5
            self.BZ = self.BW * self.NZ + self.Bb

        return self.BZ
