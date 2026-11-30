import numpy as np


rng = np.random.default_rng(69)

class SigmoidNeuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias
    def activate(self, inputs):
        z = np.dot(self.weights, inputs) + self.bias
        return 1 / (1 + np.exp(-z))

class Layer:
    def __init__(self, size:int, prevLayerSize):
        self.size = size
        self.neurons = np.array([SigmoidNeuron(rng.uniform(0, 0.1, prevLayerSize), rng.uniform(0, 0.1)) for _ in range(size)])
    def forward(self, inputs):
        return np.array([neuron.activate(inputs) for neuron in self.neurons])


class FeedForwardNetwork():
    def __init__(self, inputSize:int, layerSizes:list, outputSize:int):
        prevLayerSize = inputSize
        self.layers = []
        for i in layerSizes :
            self.layers.append(Layer(size=i, prevLayerSize=prevLayerSize))
            prevLayerSize = self.layers[-1].size
        self.outputLayer = Layer(size=outputSize, prevLayerSize=prevLayerSize)

    def forward(self, inputs):
        for i in self.layers:
            inputs = i.forward(inputs)
        return self.outputLayer.forward(inputs)

    def compute_se(self, prediction, target):
        #single prediction squared error
        return (prediction - target) ** 2

    def compute_weight_gradients(self, inputs, target, prediction):
        gradients = np.array([])

        # each weight gradient in reverse layer order appended to graidents array
        layer_inputs = inputs
        for layer in reversed(self.layers):
            # using the chain rule
            layer_outputs = np.array([neuron.activate(layer_inputs) for neuron in layer.neurons])
            for neuron in layer.neurons:
                

            




    def backpropogate(self, inputs, targets, learningRate):
        # forward pass
        predictions = self.forward(inputs)

        # compute loss
        loss = self.compute_mse(predictions, targets)

        #calculate graidients using backprop

