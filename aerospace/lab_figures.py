"""Plots for the inverse acoustics notebook. Matplotlib is optional."""

import matplotlib.pyplot as plt
import numpy as np

INK = "#152c3b"
MUTED = "#456073"
TEAL = "#036c77"
RUST = "#ae4118"
PAPER = "#fbfaf6"


def _panels(heading):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.55), facecolor=PAPER)
    fig.subplots_adjust(left=0.079, right=0.97, bottom=0.18, top=0.73, wspace=0.27)
    fig.text(0.05, 0.89, heading, color=INK, size=18, weight="bold")
    for ax in axes:
        ax.set_facecolor(PAPER)
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color("#97a3a3")
        ax.tick_params(colors=MUTED, length=0, pad=5, labelsize=9)
        ax.grid(axis="y", color="#d9deda", lw=0.7)
        ax.set_axisbelow(True)
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_color(MUTED)
            label.set_size(10)
    return fig, axes


def _title(ax, text):
    ax.set_title(text, loc="left", color=INK, weight="bold", size=12, pad=12)


def pressure_plot(echo, downstream, estimate):
    fig, axes = _panels("Can one echo predict what reaches a second microphone?")
    for ax, data, heading, amplitude, color in [
        (axes[0], echo, "01    Fit the echo", (1 - estimate) / (1 + estimate), TEAL),
        (axes[1], downstream, "02    Predict the transmitted pulse", 2 / (1 + estimate), RUST),
    ]:
        _title(ax, heading)
        ax.scatter(data.time, data.measured, color=INK, s=15, alpha=0.62, label="Noisy samples")
        ax.plot(
            data.time, amplitude * data.template, color=color, lw=2.6, label="Fitted physics"
        )
        ax.axhline(0, lw=0.8, color=MUTED, zorder=0)
        ax.set(xlabel="Time in model units", ylabel="Pressure / incident peak")
        ax.margins(y=0.18)
        ax.legend(
            loc="lower left" if amplitude < 0 else "upper left",
            fontsize=9,
            labelcolor=INK,
            frameon=False,
            handlelength=1.2,
            handletextpad=0.4,
        )
    return fig


def learning_plot(result, baseline, k, predictions):
    fig, (left, right) = _panels("Learning a parameter and learning a function")
    _title(left, "01    A known law with one unknown")
    left.axhline(baseline, ls="--", color=INK, lw=1.4, label="Least squares")
    steps = min(30, len(result.ratios))
    left.plot(
        np.arange(steps),
        result.ratios[:steps],
        marker="o",
        ms=3.5,
        color=TEAL,
        lw=2,
        label="Gradient descent",
    )
    left.set(xlabel="Update number", ylabel="Estimated area ratio")
    left.legend(loc="center right", frameon=False, labelcolor=INK, fontsize=9)
    _title(right, "02    A network beyond its examples")
    right.axvspan(0.5, 4, color="#dcebe7", lw=0, label="Training range")
    right.plot(k, k, color=INK, ls="--", lw=1.4, label="Perfect recovery")
    right.plot(k, predictions, color=RUST, lw=2.4, label="Neural network")
    for target in (3, 10):
        value = np.interp(target, k, predictions)
        right.scatter([target], [value], color=RUST, zorder=3, s=30)
        right.annotate(
            f"{value:.2f}",
            (target, value),
            xytext=(10, -17) if target == 3 else (-8, -17),
            textcoords="offset points",
            ha="left" if target == 3 else "right",
            color=RUST,
            weight="bold",
        )
    right.set(
        xlabel="True area ratio", ylabel="Estimated area ratio", xlim=(0, 10.5), ylim=(0, 11)
    )
    right.legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=9)
    return fig
