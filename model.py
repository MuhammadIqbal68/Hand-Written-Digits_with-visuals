"""Neural network: weights, forward pass, loss aur accuracy."""
import numpy as np

SIZES = [64, 32, 16, 10]                   # input, hidden 1, hidden 2, output


def create_model(rng):
    """Random weights aur zero biases banao."""
    W = [rng.normal(0, np.sqrt(2 / SIZES[i]), (SIZES[i], SIZES[i + 1])) for i in range(3)]
    b = [np.zeros(SIZES[i + 1]) for i in range(3)]
    return W, b


def forward(X, W, b):
    """Input se output tak. Har layer ka result list mein wapas aata hai."""
    a = [X]
    for l in range(3):
        z = a[-1] @ W[l] + b[l]
        if l < 2:
            a.append(np.maximum(z, 0))                     # ReLU
        else:
            e = np.exp(z - z.max(1, keepdims=True))
            a.append(e / e.sum(1, keepdims=True))          # Softmax
    return a


def loss_acc(X, y, W, b):
    p = forward(X, W, b)[-1]
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    acc = (p.argmax(1) == y).mean()
    return float(loss), float(acc)
