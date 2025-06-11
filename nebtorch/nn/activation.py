from nebtorch.tensor import Parameter, tensor
from nebtorch.nn.module import Module
from nebtorch.nn import Linear
from nebtorch.nn import Tensor
from nebtorch.utils import unbroadcast
import numpy as np
import scipy


class Sigmoid(Module):

    def forward(self, z: Tensor) -> Tensor:
        out = tensor(np.ones((1, 1))) / (tensor(np.ones((1, 1))) + (-z).exp())
        return out


class Tanh(Module):

    def forward(self, z: Tensor) -> Tensor:

        out = ((z).exp() - (-z).exp()) / ((z).exp() + (-z).exp())
        return out


class Softmax(Module):

    def __init__(self, dim: int):
        self.dim = dim

    def forward(self, z: Tensor) -> Tensor:
        z_max = z.max(dim=self.dim, keepdims=True)
        z = z - tensor(z_max.data)
        out = z.exp() / (z.exp().sum(axis=self.dim, keepdims=True))
        return out


class ReLU(Module):

    def forward(self, z: Tensor) -> Tensor:

        mask = tensor(np.where(z.data < 0, 0, 1))
        out = z * mask

        return out


class GELU(Module):

    def forward(self, z: Tensor) -> Tensor:
        requires_grad = z.requires_grad

        data = 0.5 * z.data * (1 + scipy.special.erf(z.data / np.sqrt(2)))
        out = tensor(data, requires_grad=requires_grad, operation=self)

        self.parents = (z,)

        z.children.append(out)

        self.context = (z,)
        return out

    def backward(self, grad_output: np.array, z) -> None:

        (z_input,) = self.context
        if z.requires_grad:
            z_input_grad = unbroadcast(grad_output, z_input)

            z_input_grad = z_input_grad * (
                0.5 * z_input.data * (1 + scipy.special.erf(z_input.data / np.sqrt(2)))
            )
            +(z_input.data) / (np.sqrt(2 * np.pi)) * np.exp((-z_input.data**2) / 2)

            z_input.backward(z_input_grad, z)


def scaled_dot_product_attention(
    query: Parameter,
    key: Parameter,
    value: Parameter,
    act: Module = Softmax(dim=-1),
) -> tuple[Parameter, Parameter]:
    # Scale dot product by sqrt(d_k)
    d_k = query.shape[-1]
    scores = (query @ Parameter(np.transpose(key.data, (0, 1, 3, 2)))) / np.sqrt(d_k)

    # Apply softmax to get attention weights
    attention_weights = act(scores)

    # Apply attention weights to values
    output = attention_weights @ value
    # output: (batch_size, num_heads, seq_length, head_dim)
    return output, attention_weights


class MultiheadAttention(Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
    ):
        super().__init__()

        self.num_heads = num_heads
        self.embed_dim = embed_dim

        self.dim = embed_dim // num_heads

        self.weight_query = Linear(
            in_features=embed_dim, out_features=num_heads * self.dim
        )
        self.weight_key = Linear(
            in_features=embed_dim, out_features=num_heads * self.dim
        )
        self.weight_value = Linear(
            in_features=embed_dim, out_features=num_heads * self.dim
        )

        # TODO: Add dropout layer

        self.attention = scaled_dot_product_attention

    def forward(self, query: Tensor, key: Tensor, value: Tensor):

        batch_size, seq_length, _ = query.data.shape
        # 1. Linear Projection: (batch_size, seq_length, num_heads * head_dim)
        q_proj = self.weight_query(query)
        k_proj = self.weight_query(key)
        v_proj = self.weight_query(value)

        # 2. Reshape: (batch_size, seq_length, head_dim, num_heads)
        q_proj = Parameter(
            q_proj.data.reshape(batch_size, seq_length, self.num_heads, self.dim)
        )
        k_proj = Parameter(
            k_proj.data.reshape(batch_size, seq_length, self.num_heads, self.dim)
        )
        v_proj = Parameter(
            v_proj.data.reshape(batch_size, seq_length, self.num_heads, self.dim)
        )

        # 3. Transpose: (batch_size, num_heads, seq_length, head_dim)
        q = Parameter(np.transpose(q_proj.data, (0, 2, 1, 3)))
        k = Parameter(np.transpose(k_proj.data, (0, 2, 1, 3)))
        v = Parameter(np.transpose(v_proj.data, (0, 2, 1, 3)))

        # 4. Apply scaled dot product
        out, attn = self.attention(q, k, v)

        # Concatenate head: (batch_size, seq_length, concatendated_head_dim )
        out = Parameter(out.data.reshape(batch_size, seq_length, -1))

        return out, attn
