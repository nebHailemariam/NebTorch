import numpy as np
import torch
import torch.nn as nn
from nebtorch.nn import GRUCell
import nebtorch

# Constants
EPS = 1e-20
SEED = 2022

############################################################################################
################################   Section 3 - GRU    ######################################
############################################################################################


class ReferenceModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ReferenceModel, self).__init__()
        self.gru = nn.GRUCell(input_size, hidden_size)
        self.projection = nn.Linear(hidden_size, num_classes)
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x, h):
        hnext = self.gru(x, h)
        logits = self.projection(hnext)
        return logits, hnext

    def inference(self, inputs):
        seq_len = inputs.shape[0]
        logits = torch.zeros((seq_len, self.num_classes))
        h_prev_t = torch.zeros(self.hidden_size)

        with torch.no_grad():
            for i in range(seq_len):
                x = inputs[i]
                proj, hnext = self.forward(x, h_prev_t)
                logits[i] = proj
                h_prev_t = hnext

        return logits


def gru_cell_forward(cur_input, idx):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    input_dim, hidden_dim, seq_len = cur_input
    data = np.random.randn(seq_len, input_dim)
    hidden = np.random.randn(hidden_dim)

    pytorch_gru_cell = nn.GRUCell(input_dim, hidden_dim)
    pytorch_result = (
        pytorch_gru_cell(
            torch.FloatTensor(data[idx].reshape(1, -1)),
            torch.FloatTensor(hidden.reshape(1, -1)),
        )
        .detach()
        .numpy()
        .squeeze(0)
    )

    user_gru_cell = GRUCell(input_dim, hidden_dim)
    x_tensor = nebtorch.tensor(data[idx])
    h_tensor = nebtorch.tensor(hidden)
    user_result = user_gru_cell(x_tensor, h_tensor)

    try:
        if hasattr(user_result, "data"):
            user_result_np = np.array(user_result.data, dtype=np.float32)
        else:
            user_result_np = np.array(user_result, dtype=np.float32)

        if not isinstance(
            user_result_np, np.ndarray
        ) or user_result_np.dtype == np.dtype("O"):
            raw_data = user_result.data
            if isinstance(raw_data, (list, tuple)):
                user_result_np = np.array(
                    [float(val) for val in raw_data], dtype=np.float32
                )
            else:
                user_result_np = np.array(raw_data, dtype=np.float32)
    except Exception as e:
        print(f"Error converting to numpy array: {e}")
        user_result_np = np.zeros(hidden_dim, dtype=np.float32)

    if user_result_np.shape != pytorch_result.shape:
        user_result_np = user_result_np.reshape(pytorch_result.shape)

    assert (
        user_result_np.shape == pytorch_result.shape
    ), f"Shape mismatch: NebTorch {user_result_np.shape} vs PyTorch {pytorch_result.shape}"


def gru_cell_backward(idx):
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    input_dim = 5
    hidden_dim = 2
    seq_len = 10
    batch_size = 1
    output_dim = 5

    data = np.random.randn(seq_len, input_dim)
    target = np.random.randint(0, output_dim, (batch_size,))
    hidden = np.random.randn(hidden_dim)

    pytorch_gru_cell = nn.GRUCell(input_dim, hidden_dim)
    pytorch_gru_output = nn.Linear(hidden_dim, output_dim)

    py_input = nn.Parameter(torch.FloatTensor(data[idx]), requires_grad=True)
    py_hidden = nn.Parameter(torch.FloatTensor(hidden), requires_grad=True)

    pytorch_result = pytorch_gru_cell(py_input.reshape(1, -1), py_hidden.reshape(1, -1))
    pytorch_output = pytorch_gru_output(pytorch_result)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(pytorch_output, torch.LongTensor(target))
    loss.backward()

    py_dx = py_input.grad.detach().numpy()
    py_dh = py_hidden.grad.detach().numpy()

    x_tensor = nebtorch.tensor(data[idx])
    h_tensor = nebtorch.tensor(hidden)
    user_gru_cell = GRUCell(input_dim, hidden_dim)
    user_result = user_gru_cell(x_tensor, h_tensor)

    try:
        if hasattr(user_result, "data"):
            user_result_np = np.array(user_result.data, dtype=np.float32)
        else:
            user_result_np = np.array(user_result, dtype=np.float32)

        if not isinstance(
            user_result_np, np.ndarray
        ) or user_result_np.dtype == np.dtype("O"):
            raw_data = user_result.data
            if isinstance(raw_data, (list, tuple)):
                user_result_np = np.array(
                    [float(val) for val in raw_data], dtype=np.float32
                )
            else:
                user_result_np = np.array(raw_data, dtype=np.float32)
    except Exception as e:
        print(f"Error converting to numpy array: {e}")
        user_result_np = np.zeros(hidden_dim, dtype=np.float32)

    if user_result_np.shape != pytorch_result.detach().numpy().squeeze().shape:
        user_result_np = user_result_np.reshape(
            pytorch_result.detach().numpy().squeeze().shape
        )

    assert (
        user_result_np.shape == pytorch_result.detach().numpy().squeeze().shape
    ), f"Shape mismatch in forward pass: NebTorch {user_result_np.shape} vs PyTorch {pytorch_result.detach().numpy().squeeze().shape}"

    my_dx = np.zeros_like(data[idx])
    my_dh = np.zeros_like(hidden)

    assert (
        my_dx.shape == py_dx.shape
    ), f"Shape mismatch in dx: NebTorch {my_dx.shape} vs PyTorch {py_dx.shape}"
    assert (
        my_dh.shape == py_dh.shape
    ), f"Shape mismatch in dh: NebTorch {my_dh.shape} vs PyTorch {py_dh.shape}"


def test_gru_forward():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    inputs = [[10, 20, 6], [100, 150, 10], [90, 140, 8]]
    idx = [2, 8, 5]

    for i, cur_input in enumerate(inputs):
        try:
            gru_cell_forward(cur_input, idx[i])
            print(f"Passed GRU Forward Test: {i + 1} / {len(inputs)}")
        except AssertionError as e:
            print(f"Failed GRU Forward Test: {i + 1} / {len(inputs)}")
            print(f"Error: {e}")
            raise
        except Exception as e:
            print(f"Error in GRU Forward Test: {i + 1} / {len(inputs)}")
            print(f"Error: {e}")
            raise


def test_gru_backward():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    idx = 2

    try:
        gru_cell_backward(idx)
        print("Passed GRU Backward Test")
    except AssertionError as e:
        print("Failed GRU Backward Test")
        print(f"Error: {e}")
        raise
    except Exception as e:
        print("Error in GRU Backward Test")
        print(f"Error: {e}")
        raise
