"""What happens when a small neural network sees a duct outside its training range?"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

_STEPS = 200
_RATE = 0.2


def predict(backend: str, reflection: ArrayLike) -> NDArray[np.float64]:
    """Fit a fresh network to noiseless examples, then estimate k for each signed R.

    Pass "torch" or "tensorflow". Both runs use the same initial weights and
    full-batch gradient descent. Pass all query values together to train once.
    """
    query = np.array(reflection, dtype=np.float64, order="C")
    if not np.all(np.abs(query) < 1):
        raise ValueError("A positive finite duct area ratio requires -1 < R < 1.")

    # The exact pressure relation supplies training examples. The network
    # learns log(k) so exponentiating its output always gives a positive area ratio.
    k = np.geomspace(0.5, 4.0, 64)
    x = ((1 - k) / (1 + k))[:, None]
    y = np.log(k)

    # Six hidden units each have an input weight, bias and output weight.
    # One shared output bias brings the parameter count to 19.
    w, b, v = np.random.default_rng(7).normal(0, 0.5, size=(3, 6))
    initial = (w, b, v, np.array(0.0))
    points = query.reshape(-1, 1)
    if backend == "torch":
        log_ratio = _torch(x, y, points, initial)
    elif backend == "tensorflow":
        log_ratio = _tensorflow(x, y, points, initial)
    else:
        raise ValueError("Choose 'torch' or 'tensorflow'.")
    return np.exp(log_ratio).reshape(query.shape)


def _torch(x, y, points, initial):
    import torch

    x, y, points = (torch.from_numpy(a) for a in (x, y, points))
    params = [torch.tensor(a, device="cpu", requires_grad=True) for a in initial]
    w, b, v, bias = params

    def forward(r):
        hidden = torch.tanh(r * w + b)
        return (hidden * v).sum(dim=1) + bias

    for _ in range(_STEPS):
        loss = ((forward(x) - y) ** 2).mean()
        gradients = torch.autograd.grad(loss, params)
        # The next iteration starts a new graph from the updated weights.
        with torch.no_grad():
            for param, grad in zip(params, gradients, strict=True):
                param -= _RATE * grad

    with torch.no_grad():
        return forward(points).numpy()


def _tensorflow(x, y, points, initial):
    import tensorflow as tf

    with tf.device("/CPU:0"):
        x, y, points = (tf.constant(a) for a in (x, y, points))
        params = [tf.Variable(a) for a in initial]
        w, b, v, bias = params

        def forward(r):
            hidden = tf.tanh(r * w + b)
            return tf.reduce_sum(hidden * v, axis=1) + bias

        for _ in range(_STEPS):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((forward(x) - y) ** 2)
            gradients = tape.gradient(loss, params)
            for param, grad in zip(params, gradients, strict=True):
                param.assign_sub(_RATE * grad)

        return forward(points).numpy()
