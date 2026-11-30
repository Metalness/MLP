import nn
import numpy as np

ffn = nn.FeedForwardNetwork(inputSize=2, layerSizes=[2], outputSize=1)
 
print(ffn.forward(np.array([0.5, 0.5])))
