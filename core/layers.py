import numpy as np

class Layer_Dense:
    def __init__(self, n_inputs, n_neurons):
        # Initialize weights with small random numbers (Standard practice)
        # We use 0.01 so the values don't explode at the start
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.inputs = inputs
        # The Core Math: Output = (Inputs * Weights) + Biases
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        # Gradients for weights, biases, and inputs
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)
        return self.dinputs