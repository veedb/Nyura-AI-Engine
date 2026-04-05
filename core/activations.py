import numpy as np

class ReLU:
    def forward(self, inputs):
        self.inputs = inputs
        # SAVE the result to self.output so the next layer can see it
        self.output = np.maximum(0, inputs)
        return self.output

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0
        return self.dinputs
  

class Softmax:
    """
    Softmax is used at the very end to turn scores into probabilities (0% to 100%).
    Essential for classifying digits (0-9).
    """
    def forward(self, inputs):
        # Subtract max for numerical stability (Senior move!)
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities
        return probabilities

 