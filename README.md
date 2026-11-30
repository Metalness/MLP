# My implemenation of MLPs from scratch

A modular Multi-Layer Perceptron (MLP) engine built from scratch using only NumPy.

## Features
* **Arbitrary Depth & Modular Activations:** Configure each layer independently (`"sigmoid"`, `"relu"`, `"softmax"`).
* **Loss Functions:** Mean Squared Error (`"mse"`) and Categorical Cross-Entropy (`"cross_entropy"`).
* **Optimizers:** Full-Batch Gradient Descent and Mini-Batch SGD.

## Usage Example
```python
import numpy as np
from nn import Network

nn = Network(
    sizes=(784, 128, 64, 10),
    types=("relu", "relu", "softmax"),
    loss_type="cross_entropy",
    rng_seed=12345
)

nn.train_minibatch_sgd((X_train, Y_train), epochs=13, learning_rate=2.85, batch_size=64)

probs = nn.forward(X_test)           # shape: (10, m)
predictions = np.argmax(probs, axis=0)  # shape: (m,)
```

## Tensor Shapes
* `X_train` → `(n_in, m)` (e.g., `(784, m)`)
* `Y_train` → `(n_out, m)` (e.g., `(10, m)` one-hot encoded)
* `nn.forward(X_test)` → `(n_out, m)`
* `predictions` → `(m,)`

*(where `m` is the number of samples)*
