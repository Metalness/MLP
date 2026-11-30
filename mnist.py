from nn import Network
import numpy as np

def load_data(path):
    with np.load(path) as f:
        x_train, y_train = f['x_train'], f['y_train']
        x_test, y_test = f['x_test'], f['y_test']
        return (x_train, y_train), (x_test, y_test)

(x_train, y_train), (x_test, y_test) = load_data('./mnist.npz')

X_train = (x_train.reshape(60000, 784) / 255.0).T  # shape: (784, 60000)
X_test = (x_test.reshape(10000, 784) / 255.0).T    # shape: (784, 10000)

Y_train = np.eye(10)[y_train].T                    # shape: (10, 60000)
Y_test = np.eye(10)[y_test].T                      # shape: (10, 10000)


nn = Network((784, 128, 64, 10))
nn.train_minibatch_sgd((X_train, Y_train), epochs=10, learning_rate=2, batch_size=64)

test_result = nn.forward(X_test)[0]
predictions = np.argmax(test_result, axis=0)
true_digits = np.argmax(Y_test, axis=0)

accuracy = np.mean(predictions == true_digits) * 100
print(f"Test Accuracy: {accuracy:.2f}%")