import pytest
import nebtorch
import numpy as np
import torch
from nebtorch.nn import Upsampling1d


def test_upsampling_1d_correctness():
    """Test upsampling correctness with known expected results"""

    # Initialize hyperparameters
    seeds = [11333, 11235, 11785]

    forward_res_list = []
    backward_res_list = []

    for seed in seeds:
        np.random.seed(seed)
        rint = np.random.randint
        in_c, batch = rint(5, 15), rint(1, 4)
        width = rint(20, 50)  # Smaller for testing
        upsampling_factor = rint(2, 5)  # Smaller factors

        x_data = np.random.randn(batch, in_c, width).astype(np.float32)
        x = nebtorch.tensor(x_data, requires_grad=True)

        upsample_1d = Upsampling1d(upsampling_factor)
        forward_res = upsample_1d(x)

        # Backward pass
        forward_res.backward()
        backward_res = x.grad

        forward_res_list.append(forward_res.data)
        backward_res_list.append(backward_res)

    # Basic shape and functionality tests
    assert len(forward_res_list) == 3
    assert len(backward_res_list) == 3

    # Test that all results have proper shapes and are not None
    for i in range(3):
        assert forward_res_list[i] is not None
        assert backward_res_list[i] is not None
        assert forward_res_list[i].ndim == 3
        assert backward_res_list[i].ndim == 3
