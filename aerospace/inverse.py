"""Recover a duct area ratio from an echo, then predict the other microphone.

The finite-volume solver makes the measurements. Only the analytic reflection
law is differentiated. Each backend is optional and imported on demand.
"""

import argparse
from dataclasses import dataclass

import numpy as np

from .duct import pulse, simulate


@dataclass(frozen=True)
class Probe:
    time: np.ndarray
    template: np.ndarray
    clean: np.ndarray
    measured: np.ndarray


@dataclass(frozen=True)
class Fit:
    ratios: np.ndarray
    losses: np.ndarray
    gradients: np.ndarray

    @property
    def ratio(self):
        return float(self.ratios[-1])


def record(*, ratio=3.0, noise=0.03, seed=17):
    """Sample two separated pulses, with independent Gaussian instrument noise."""
    if noise < 0 or not np.isfinite(noise):
        raise ValueError("noise must be a finite, nonnegative standard deviation")
    run = simulate(cells=800, ratio=ratio, end_time=2.2)
    rng = np.random.default_rng(seed)

    def probe(x):
        # Travel time is 1 to the step, then |x| to the microphone (c = 1).
        center = 1 + abs(x)
        node = np.argmin(abs(run.x - x))
        indexes = np.flatnonzero(abs(run.t - center) <= 0.36 + 1e-12)[::3]
        time = run.t[indexes]
        clean = run.pressure[indexes, node]
        measured = clean + rng.normal(0, noise, time.size)
        return Probe(time, pulse(time - center), clean, measured)

    return probe(-0.6), probe(0.8)


def reflection(ratio):
    return (1 - ratio) / (1 + ratio)


def least_squares(probe):
    """Project onto the known pulse and invert the reflection law."""
    q = probe.template
    r = np.dot(q, probe.measured) / np.dot(q, q)
    if not -1 < r < 1:
        raise ValueError("No finite positive duct ratio fits this reflection coefficient")
    return float((1 - r) / (1 + r))


def transmission_rmse(probe, ratio):
    predicted = 2 / (1 + ratio) * probe.template
    return float(np.sqrt(np.mean((predicted - probe.measured) ** 2)))


def _torch_stepper(probe, initial):
    import torch

    theta = torch.tensor(np.log(initial), dtype=torch.float64, requires_grad=True)
    q = torch.tensor(probe.template, dtype=torch.float64)
    y = torch.tensor(probe.measured, dtype=torch.float64)

    def step(rate):
        k = theta.exp()
        residual = reflection(k) * q - y
        loss = residual.square().sum() / q.square().sum()
        (gradient,) = torch.autograd.grad(loss, theta)
        with torch.no_grad():
            theta.sub_(rate * gradient)
        return k.item(), loss.item(), gradient.item()

    return step


def _tensorflow_stepper(probe, initial):
    import tensorflow as tf

    theta = tf.Variable(np.log(initial), dtype=tf.float64)
    q = tf.constant(probe.template, dtype=tf.float64)
    y = tf.constant(probe.measured, dtype=tf.float64)

    def step(rate):
        with tf.GradientTape() as tape:
            k = tf.exp(theta)
            residual = reflection(k) * q - y
            loss = tf.reduce_sum(residual**2) / tf.reduce_sum(q**2)
        gradient = tape.gradient(loss, theta)
        theta.assign_sub(rate * gradient)
        return float(k), float(loss), float(gradient)

    return step


def fit(probe, backend, *, initial=1.0, steps=100, rate=1.0):
    """Minimize normalized squared error over log(k). Include the starting point."""
    if initial <= 0 or not np.isfinite(initial) or steps < 0 or not 0 < rate <= 2:
        raise ValueError("Use initial > 0, steps >= 0 and 0 < rate <= 2")
    steppers = {"torch": _torch_stepper, "tensorflow": _tensorflow_stepper}
    if backend not in steppers:
        raise ValueError("Choose torch or tensorflow")
    step = steppers[backend](probe, initial)
    records = [step(rate) for _ in range(steps)]
    records.append(step(0.0))  # Read the final loss without another update.
    return Fit(*np.array(records).T)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=["both", "torch", "tensorflow"], default="both")
    cli.add_argument("--ratio", type=float, default=3.0)
    cli.add_argument("--noise", type=float, default=0.03)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--steps", type=int, default=100)
    args = cli.parse_args()
    echo, downstream = record(ratio=args.ratio, noise=args.noise, seed=args.seed)
    print(
        f"Synthetic duct, actual k = {args.ratio:g}, noise SD = {args.noise:g}, seed = {args.seed}"
    )
    print(f"{'Method':<18}{'Area ratio':>12}{'Holdout RMSE':>16}")
    methods = ["torch", "tensorflow"] if args.backend == "both" else [args.backend]
    estimates = {"Initial guess": 1.0, "Least squares": least_squares(echo)}
    for method in methods:
        estimates[method] = fit(echo, method, steps=args.steps).ratio
    for name, k in estimates.items():
        print(f"{name:<18}{k:>12.6f}{transmission_rmse(downstream, k):>16.6f}")


if __name__ == "__main__":
    main()
