"""
Neural Network Implementation: Simple Feedforward Neural Network
This implementation demonstrates a simple feedforward neural network with one hidden layer.
"""

import numpy as np

class SimpleNN:
    def __init__(self, input_size, hidden_size, output_size):
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))

    def forward(self, X):
        self.hidden = np.dot(X, self.W1) + self.b1
        self.hidden = np.maximum(0, self.hidden)  # ReLU activation
        output = np.dot(self.hidden, self.W2) + self.b2
        return output

    # Method for training, loss calculation, etc., can be added here.