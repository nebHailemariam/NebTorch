import nebtorch
import numpy as np
import traceback
from nebtorch.nn import MaxPool2d_stride1, MeanPool2d_stride1, MeanPool2d, MaxPool2d
import torch
import torch.nn as nn
from torch.autograd import Variable


def test_MaxPool2d_stride1():

    seeds = [11485, 11685, 11785]

    maxpool_forward_res_list = []
    maxpool_backward_res_list = []
    for __ in seeds:
        np.random.seed(__)

        kernel = np.random.randint(3, 7)
        stride = 1
        width = np.random.randint(50, 100)
        in_c = np.random.randint(5, 15)
        batch = np.random.randint(1, 4)

        x = np.random.randn(batch, in_c, width, width)
        x = nebtorch.tensor(x, requires_grad=True)

        maxpool2d_stride1 = MaxPool2d_stride1(kernel)

        maxpool_forward_res = maxpool2d_stride1.forward(x)

        maxpool2d_stride1.backward(maxpool_forward_res.data, None)

        maxpool_forward_res_list.append(maxpool_forward_res.data)
        maxpool_backward_res = x.grad
        maxpool_backward_res_list.append(maxpool_backward_res)

    ep_fres_arr = np.empty(3, object)
    ep_bres_arr = np.empty(3, object)
    ep_fres_arr[:] = maxpool_forward_res_list
    ep_bres_arr[:] = maxpool_backward_res_list

    expected_res = np.load("tests/data/maxpool2d_stride1_res.npz", allow_pickle=True)

    for i in range(3):
        assert expected_res["maxpool_forward_res_list"][i].shape == ep_fres_arr[i].shape
        assert (
            expected_res["maxpool_backward_res_list"][i].shape == ep_bres_arr[i].shape
        )
        assert np.allclose(expected_res["maxpool_forward_res_list"][i], ep_fres_arr[i])
        assert np.allclose(expected_res["maxpool_backward_res_list"][i], ep_bres_arr[i])


def mean_pool_correctness_stride1():

    kernel = np.random.randint(3, 7)
    stride = 1
    width = np.random.randint(50, 100)
    in_c = np.random.randint(5, 15)
    batch = np.random.randint(1, 4)

    x = np.random.randn(batch, in_c, width, width)
    x = nebtorch.tensor(x, requires_grad=True)

    torch_model = nn.functional.avg_pool2d

    test_model = MeanPool2d_stride1(kernel)

    x1 = Variable(torch.tensor(x), requires_grad=True)
    y1 = torch_model(x1, kernel, stride)
    torch_y = y1.detach().numpy()
    y1.backward(y1)
    x1p = x1.grad
    torch_xp = x1p.detach().numpy()

    y2 = test_model.forward(x)

    test_y = y2

    assert test_y.shape == torch_y.shape
    assert np.allclose(test_y, torch_y, rtol=1e-5, atol=1e-8)

    x2p = test_model.backward(y2)

    test_xp = x2p

    assert test_xp.shape == torch_xp.shape
    assert np.allclose(test_xp, torch_xp, rtol=1e-5, atol=1e-8)


def test_MaxPool2d_correctness():

    seeds = [11485, 11685, 11785]

    maxpool_forward_res_list = []
    maxpool_backward_res_list = []
    for __ in seeds:
        np.random.seed(__)

        kernel = np.random.randint(3, 7)
        stride = np.random.randint(3, 5)
        width = np.random.randint(50, 100)
        in_c = np.random.randint(5, 15)
        batch = np.random.randint(1, 4)

        x = np.random.randn(batch, in_c, width, width)
        x = nebtorch.tensor(x, requires_grad=True)

        maxpool2d = MaxPool2d(kernel, stride)

        maxpool_forward_res = maxpool2d.forward(x)

        maxpool_forward_res.backward(maxpool_forward_res.data)

        maxpool_forward_res_list.append(maxpool_forward_res.data)
        maxpool_backward_res = x.grad
        maxpool_backward_res_list.append(maxpool_backward_res)

    ep_fres_arr = np.empty(3, object)
    ep_bres_arr = np.empty(3, object)
    ep_fres_arr[:] = maxpool_forward_res_list
    ep_bres_arr[:] = maxpool_backward_res_list

    expected_res = np.load("tests/data/maxpool2d_res.npz", allow_pickle=True)

    for i in range(3):
        assert expected_res["maxpool_forward_res_list"][i].shape == ep_fres_arr[i].shape
        assert (
            expected_res["maxpool_backward_res_list"][i].shape == ep_bres_arr[i].shape
        )
        assert np.allclose(expected_res["maxpool_forward_res_list"][i], ep_fres_arr[i])
        assert np.allclose(expected_res["maxpool_backward_res_list"][i], ep_bres_arr[i])


def assertions(test_val, expected_val, test_type, var_name):
    """Helper function for assertions in mean_pool_correctness"""
    if test_type == "type":
        return isinstance(test_val, type(expected_val))
    elif test_type == "shape":
        return test_val.shape == expected_val.shape
    elif test_type == "closeness":
        return np.allclose(test_val, expected_val, rtol=1e-5, atol=1e-8)
    return False


def mean_pool_correctness():

    scores_dict = [0, 0]

    kernel = np.random.randint(3, 7)
    stride = np.random.randint(3, 5)
    width = np.random.randint(50, 100)
    in_c = np.random.randint(5, 15)
    batch = np.random.randint(1, 4)

    x = np.random.randn(batch, in_c, width, width)

    torch_model = nn.functional.avg_pool2d

    test_model = MeanPool2d(kernel, stride)

    x1 = Variable(torch.tensor(x), requires_grad=True)
    y1 = torch_model(x1, kernel, stride)
    torch_y = y1.detach().numpy()
    y1.backward(y1)
    x1p = x1.grad
    torch_xp = x1p.detach().numpy()

    y2 = test_model.forward(x)
    test_y = y2

    assert test_y.shape == torch_y.shape
    assert np.allclose(test_y, torch_y, rtol=1e-5, atol=1e-8)

    x2p = test_model.backward(y2)

    test_xp = x2p

    assert test_xp.shape == torch_xp.shape
    assert test_xp == torch_xp
    assert test_xp == torch_xp
