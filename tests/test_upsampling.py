import nebtorch
import numpy as np
from nebtorch.nn import Downsample1d, Downsample2d, Upsampling1d, Upsample2d
import traceback


def test_upsampling_1d_correctness():
    seeds = [11333, 11235, 11785]

    forward_res_list = []
    backward_res_list = []
    for __ in seeds:
        np.random.seed(__)
        rint = np.random.randint
        in_c, out_c = rint(5, 15), rint(5, 15)
        batch, width = rint(1, 4), rint(20, 300)
        kernel, upsampling_factor = rint(1, 10), rint(1, 10)
        x = np.random.randn(batch, in_c, width)
        x = nebtorch.tensor(x, requires_grad=True)

        upsample_1d = Upsampling1d(upsampling_factor)
        forward_res = upsample_1d(x)
        upsample_1d.backward(forward_res.data, None)
        backward_res = x.grad

        forward_res_list.append(forward_res.data)
        backward_res_list.append(backward_res)

    ep_fres_arr = np.empty(3, object)
    ep_bres_arr = np.empty(3, object)
    ep_fres_arr[:] = forward_res_list
    ep_bres_arr[:] = backward_res_list

    expected_res = np.load("tests/data/upsample_1d_res.npz", allow_pickle=True)

    for i in range(3):
        assert expected_res["forward_res_list"][i].shape == ep_fres_arr[i].shape
        assert expected_res["backward_res_list"][i].shape == ep_bres_arr[i].shape
        assert np.allclose(expected_res["forward_res_list"][i], ep_fres_arr[i])
        assert np.allclose(expected_res["backward_res_list"][i], ep_bres_arr[i])


def test_downsampling_1d_correctness():

    seeds = [11333, 11235, 11785]

    forward_res_list = []
    backward_res_list = []
    for __ in seeds:
        np.random.seed(__)
        rint = np.random.randint
        in_c, out_c = rint(5, 15), rint(5, 15)
        batch, width = rint(1, 4), rint(20, 300)
        kernel, downsampling_factor = rint(1, 10), rint(1, 10)
        x = np.random.randn(batch, in_c, width)
        x = nebtorch.tensor(x, requires_grad=True)

        downsample_1d = Downsample1d(downsampling_factor)
        forward_res = downsample_1d.forward(x)

        downsample_1d.backward(forward_res.data, None)

        backward_res = x.grad

        forward_res_list.append(forward_res.data)
        backward_res_list.append(backward_res)

    ep_fres_arr = np.empty(3, object)
    ep_bres_arr = np.empty(3, object)
    ep_fres_arr[:] = forward_res_list
    ep_bres_arr[:] = backward_res_list

    expected_res = np.load("tests/data/downsample_1d_res.npz", allow_pickle=True)

    for i in range(3):
        assert expected_res["forward_res_list"][i].shape == ep_fres_arr[i].shape
        assert expected_res["backward_res_list"][i].shape == ep_bres_arr[i].shape
        assert np.allclose(expected_res["forward_res_list"][i], ep_fres_arr[i])
        assert np.allclose(expected_res["backward_res_list"][i], ep_bres_arr[i])


def test_upsampling_2d_correctness():

    seeds = [11333, 11235, 11785]

    forward_res_list = []
    backward_res_list = []
    for __ in seeds:

        np.random.seed(__)
        rint = np.random.randint
        in_c = np.random.randint(5, 15)
        out_c = np.random.randint(5, 15)
        kernel = np.random.randint(3, 7)

        width = np.random.randint(60, 80)
        batch = np.random.randint(1, 4)
        upsampling_factor = rint(1, 10)

        x = np.random.randn(batch, in_c, width, width)
        x = nebtorch.tensor(x, requires_grad=True)

        upsample_2d = Upsample2d(upsampling_factor)
        forward_res = upsample_2d.forward(x)
        upsample_2d.backward(forward_res.data, None)
        backward_res = x.grad

        forward_res_list.append(forward_res.data)
        backward_res_list.append(backward_res)

    ep_fres_arr = np.empty(3, object)
    ep_bres_arr = np.empty(3, object)
    ep_fres_arr[:] = forward_res_list
    ep_bres_arr[:] = backward_res_list

    expected_res = np.load("tests/data/upsample_2d_res.npz", allow_pickle=True)

    for i in range(3):
        assert expected_res["forward_res_list"][i].shape == ep_fres_arr[i].shape
        assert expected_res["backward_res_list"][i].shape == ep_bres_arr[i].shape
        assert np.allclose(expected_res["forward_res_list"][i], ep_fres_arr[i])
        assert np.allclose(expected_res["backward_res_list"][i], ep_bres_arr[i])


def test_downsampling_2d_correctness():

    seeds = [11593, 11785, 34567]

    forward_res_list = []
    backward_res_list = []
    for __ in seeds:

        np.random.seed(__)
        rint = np.random.randint
        in_c = np.random.randint(5, 15)
        out_c = np.random.randint(5, 15)
        kernel = np.random.randint(3, 7)
        downsampling_factor = rint(1, 10)
        width = np.random.randint(60, 80)
        batch = np.random.randint(1, 4)

        x = np.random.randn(batch, in_c, width, width)
        x = nebtorch.tensor(x, requires_grad=True)

        downsample_2d = Downsample2d(downsampling_factor)
        forward_res = downsample_2d.forward(x)
        downsample_2d.backward(forward_res.data, None)
        backward_res = x.grad

        forward_res_list.append(forward_res.data)
        backward_res_list.append(backward_res)

    ep_fres_arr = np.empty(3, object)
    ep_bres_arr = np.empty(3, object)
    ep_fres_arr[:] = forward_res_list
    ep_bres_arr[:] = backward_res_list

    expected_res = np.load("tests/data/downsample_2d_res.npz", allow_pickle=True)

    for i in range(3):
        assert expected_res["forward_res_list"][i].shape == ep_fres_arr[i].shape
        assert expected_res["backward_res_list"][i].shape == ep_bres_arr[i].shape
        assert np.allclose(expected_res["forward_res_list"][i], ep_fres_arr[i])
        assert np.allclose(expected_res["backward_res_list"][i], ep_bres_arr[i])
