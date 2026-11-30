from nn import Network
import numpy as np

# Generate 200 2D points (x1, x2) in [-1, 1]
test_rng = np.random.default_rng(42)
X = test_rng.uniform(-1, 1, size=(2, 200))

# Label = 1 if point is outside radius 0.65 (outer ring), 0 if inside (inner circle)
radius = np.sqrt(X[0]**2 + X[1]**2)
Y = (radius > 0.65).astype(float).reshape(1, 200)

# Train a deeper 3-layer network: 2 inputs -> 8 hidden -> 6 hidden -> 1 output
nn = Network((2, 8, 6, 1))
nn.train_minibatch_sgd((X, Y), epochs=3000, learning_rate=5, batch_size=64)

# Check accuracy on the dataset
preds = (nn.forward(X)[0] > 0.5).astype(float)
accuracy = np.mean(preds == Y) * 100
print(f"Final Accuracy: {accuracy:.2f}%")
