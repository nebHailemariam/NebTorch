import numpy as np
from nebtorch import Module
from nebtorch.nn import Linear, ReLU
from nebtorch import Tensor
import nebtorch
from nebtorch.nn import CrossEntropyLoss, Softmax
from nebtorch.optim import SGD
from sklearn import datasets
from sklearn.model_selection import train_test_split


class MLP(Module):

    def __init__(self, in_features: int, out_features: int):
        super().__init__()

        self.linear_1 = Linear(in_features=in_features, out_features=256)
        self.act = ReLU()
        self.linear_2 = Linear(in_features=256, out_features=out_features)

    def forward(self, input: Tensor):

        out = self.linear_1(input)
        out = self.act(out)
        logits = self.linear_2(out)
        return logits


iris = datasets.load_iris()
X = iris.data
Y = iris.target

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

X_train = nebtorch.tensor(X_train)
Y_train = nebtorch.tensor(Y_train)
X_test = nebtorch.tensor(X_test)
Y_test = nebtorch.tensor(Y_test)


INPUT_FEATURES = X_train.shape[1]
NUM_CLASSES = np.max(Y) + 1
EPOCHS = 100

model = MLP(INPUT_FEATURES, NUM_CLASSES)

criterion = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=0.01)

batch_size = 5
num_batches = X_train.shape[0] // batch_size


for epoch in range(EPOCHS):
    for i in range(num_batches):

        model.train()
        optimizer.zero_grad()

        start_idx = i * batch_size
        end_idx = start_idx + batch_size

        input = X_train[start_idx:end_idx]
        target = Y_train[start_idx:end_idx]

        out = model(input)

        loss = criterion(out, target)

        loss.backward()

        optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch} loss: {loss.data.item()}")


model.eval()
out = model(X_test)
loss = criterion(out, Y_test)

softmax = Softmax(dim=1)
print(
    f"Accuracy: {np.sum(np.argmax(softmax(out).data, axis=1) == Y_test.data) / Y_test.shape[0] * 100}%",
)
