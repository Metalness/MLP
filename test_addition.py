from nn import Network
import numpy as np

# Addition dataset (scaled between 0 and 1 so Sigmoid can output the exact sum)
X = np.array([[0.1, 0.2, 0.3, 0.4, 0.1, 0.5, 0.2, 0.6],
              [0.2, 0.1, 0.4, 0.2, 0.7, 0.3, 0.5, 0.3]])  # shape (2, 8)

Y = np.array([[0.3, 0.3, 0.7, 0.6, 0.8, 0.8, 0.7, 0.9]])  # shape (1, 8)

nn = Network((2, 6, 1))
nn.train((X, Y), epochs=5000, learning_rate=0.5)

# Test on a brand new addition it has NEVER seen before (0.3 + 0.5 = 0.8):
test_input = np.array([[0.01], [0.5]])
print("0.3 + 0.5 prediction:", nn.forward(test_input)[0])
