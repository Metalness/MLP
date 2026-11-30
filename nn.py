import numpy as np


"""
Inputs are (n, m) where n is the number of features and m is the number of samples
Weights are (k, n) where k is the number of neurons in the layer, and n is the number of features in the input
Biases are (k, 1) where k is the number of neurons in the layer

--- 2-Layer Backprop Cheat Sheet (MSE Loss, Sigmoid g'(Z) = A * (1 - A)) ---

Layer 2 (Output):
1. dZ2 = 2 * (A2 - Y) * (A2 * (1 - A2))
2. dW2 = dZ2 @ A1.T
3. dB2 = np.sum(dZ2, axis=1, keepdims=True)

Layer 1 (Hidden):
4. dZ1 = (W2.T @ dZ2) * (A1 * (1 - A1))
5. dW1 = dZ1 @ X.T
6. dB1 = np.sum(dZ1, axis=1, keepdims=True)
"""


rng = np.random.default_rng(69)

class Layer:
    def __init__(self, size:int, input_size:int):
        self.weights = rng.uniform(-0.5, 0.5, size=(size, input_size))
        self.bias = rng.uniform(-0.5, 0.5, size=(size,1))
    def forward(self, inputs):
        """
        Returns (activated output, non-activated output)
        """
        #expecting inputs as (n,m), weights as (k,n), bias as (k,1) and output as (k,m)
        z = self.weights @ inputs + self.bias
        return 1 / (1 + np.exp(-z)), z

class Network:
    def __init__(self, sizes:tuple):
        self.layers = []
        for i in range(1, len(sizes)):
            self.layers.append(Layer(sizes[i], sizes[i-1]))
    def forward(self, inputs):
        """
        Returns (network output, layer wise activated output, layer wise non-activated output)
        """
        activated_outputs = []
        non_activated_outputs = []

        input = inputs
        for i in self.layers:
            input = i.forward(input)
            activated_outputs.append(input[0])
            non_activated_outputs.append(input[1])
            input = input[0]
        return input, activated_outputs, non_activated_outputs
    

    def backward(self, inputs, results):
        """
        Expects inputs as (n, m) and results as expected outcome (n,1)
        """
        forward_result = self.forward(inputs)

        dZ = 2 * (forward_result[0] - results) * forward_result[1][-1] * (1 - forward_result[1][-1])

        gradients = []

        for layer_index in range(len(self.layers) - 1, -1, -1):
            prev_activation = forward_result[1][layer_index - 1]
            if layer_index == 0:
                prev_activation = inputs                
                
            dW = dZ @ prev_activation.T
            dB = np.sum(dZ, axis=1, keepdims=True)
            dZ = self.layers[layer_index].weights .T  @  dZ  * prev_activation * (1 - prev_activation)
            gradients.append((dW,dB))

        return gradients







nn = Network((2,3,7))
print(nn.forward(np.array([[1], [1]])))