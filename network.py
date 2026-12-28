"""A neural network with two hidden layers, written from scratch: no PyTorch, no scikit-learn."""

import numpy as np


class Network:
    def __init__(self, inputs, hidden, seed=0):
        rng = np.random.default_rng(seed)
        sizes = [inputs, hidden, hidden, 1]
        # Small random weights, scaled so signals neither vanish nor explode through ReLU.
        self.weights = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]

    def parameters(self):
        return [*self.weights, *self.biases]

    def forward(self, x):
        """Every layer's output, the input first and the prediction last."""
        outputs = [x]
        for layer, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = outputs[-1] @ w + b
            is_last = layer == len(self.weights) - 1
            outputs.append(z if is_last else np.maximum(z, 0))
        return outputs

    def predict(self, x):
        return self.forward(x)[-1][:, 0]

    def gradients(self, x, y):
        """How the mean squared error changes with each parameter, by backpropagation."""
        outputs = self.forward(x)
        error = 2 * (outputs[-1] - y[:, None]) / len(x)
        weight_grads, bias_grads = [], []
        for layer in reversed(range(len(self.weights))):
            weight_grads.insert(0, outputs[layer].T @ error)
            bias_grads.insert(0, error.sum(axis=0))
            # Pass the error back a layer; ReLU lets it through only where it was active.
            error = (error @ self.weights[layer].T) * (outputs[layer] > 0)
        return [*weight_grads, *bias_grads]


class Adam:
    """Gradient descent with a step size that adapts to each parameter."""

    def __init__(self, parameters, learning_rate):
        self.parameters, self.learning_rate, self.steps = parameters, learning_rate, 0
        self.mean = [np.zeros_like(p) for p in parameters]
        self.square = [np.zeros_like(p) for p in parameters]

    def step(self, gradients):
        self.steps += 1
        for p, g, m, s in zip(self.parameters, gradients, self.mean, self.square):
            m += 0.1 * (g - m)
            s += 0.001 * (g * g - s)
            fair_m = m / (1 - 0.9**self.steps)
            fair_s = s / (1 - 0.999**self.steps)
            p -= self.learning_rate * fair_m / (np.sqrt(fair_s) + 1e-8)
