"""Regenerate the overview and convergence figures with no external assets."""

from math import pi
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Wedge

from . import duct, kepler
from .__main__ import report
from .schwarzschild import Geodesic

INK = "#101F2A"
CYAN = "#7DE3D3"
ORANGE = "#FF9465"
MILK = "#F5F3E9"
GRAY = "#ABBDC3"
OUT = Path("docs")


def overview():
    fig = plt.figure(figsize=(15, 7.1), facecolor=INK)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": MILK})
    fig.text(
        0.038,
        0.915,
        "AEROSPACE   /   NUMERICAL EXPERIMENTS",
        font="DejaVu Sans Mono",
        color=CYAN,
        size=12,
    )
    fig.text(
        0.96,
        0.915,
        "ODE  +  PDE      //      01   —   03",
        font="DejaVu Sans Mono",
        ha="right",
        color=GRAY,
        size=11,
    )
    fig.text(0.037, 0.803, "Which effects survive a finer grid?", size=33, weight="bold")
    for j, (heading, description) in enumerate(
        [
            ("01   Kepler orbit", "Numerical drift   /   velocity Verlet"),
            ("02   Schwarzschild orbit", "Physical precession   /   geodesic"),
            ("03   Duct expansion", "Wave scattering   /   leapfrog"),
        ]
    ):
        x = 0.04 + 0.316 * j
        fig.add_artist(
            plt.Line2D([x, x + 0.284], [0.746, 0.746], color=GRAY, alpha=0.4, linewidth=0.75)
        )
        fig.text(x, 0.68, heading, fontsize=17, weight="bold")
        fig.text(x, 0.631, description, color=GRAY, fontsize=11)
    ax = fig.add_axes([0.038, 0.167, 0.282, 0.411], facecolor=INK)
    ax.axis("off")
    ax.set_aspect("equal")
    path = kepler.orbit("verlet", periods=50)
    for j in range(50):
        x, y = path[j * 128 : (j + 1) * 128 + 1, :2].T
        ax.plot(x, y, color=CYAN, lw=0.62, alpha=0.21)
    t = np.linspace(0, 2 * pi, 500)
    ax.plot(np.cos(t) - 0.5, np.sin(t) * np.sqrt(0.75), "--", color=MILK, lw=1.3)
    alpha = kepler.apsidal_angle(path)[-1]
    ax.plot([0, 0.83], [0, 0], ls="--", color=MILK, lw=0.9)
    ax.plot([0, 0.83 * np.cos(alpha)], [0, 0.83 * np.sin(alpha)], color=ORANGE, lw=1.5)
    ax.scatter(0, 0, c=ORANGE, s=47, zorder=5)
    ax.add_patch(Wedge((0, 0), 0.77, np.degrees(alpha), 0, width=0.015, color=ORANGE))
    ax.set_xlim(-1.62, 1.04)
    ax.set_ylim(-0.97, 1.32)
    ax2 = fig.add_axes([0.353, 0.167, 0.282, 0.411], facecolor=INK)
    ax2.axis("off")
    ax2.set_aspect("equal")
    g = Geodesic()
    phi, r, events = g.integrate(cycles=8)
    for j, (lower, upper) in enumerate(zip(np.r_[0, events[:-1]], events, strict=True)):
        mask = (phi >= lower) & (phi <= upper)
        ax2.plot(
            r[mask] * np.cos(phi[mask]),
            r[mask] * np.sin(phi[mask]),
            color=CYAN if j else ORANGE,
            lw=1.25 if j else 2,
            alpha=0.68 if j else 1,
            zorder=2 if j else 3,
        )
    ax2.add_patch(Circle((0, 0), 2, fc="#03090D", ec=GRAY, lw=0.8))
    periapsis = g.p / (1 + g.e)
    for a in [0, events[0]]:
        ax2.plot(
            [0, periapsis * np.cos(a)], [0, periapsis * np.sin(a)], lw=0.9, c=ORANGE, ls="--"
        )
        ax2.scatter(periapsis * np.cos(a), periapsis * np.sin(a), s=27, c=ORANGE, zorder=5)
    ax2.set(xlim=(-21, 21), ylim=(-21, 21))
    ax3 = fig.add_axes([0.675, 0.185, 0.277, 0.377], facecolor=INK)
    data = duct.simulate()
    cmap = LinearSegmentedColormap.from_list("pressure", [ORANGE, INK, CYAN])
    ax3.imshow(
        data.pressure, extent=(-2, 2, 2, 0), aspect="auto", cmap=cmap, vmin=-0.65, vmax=0.65
    )
    ax3.axvline(0, ls=":", color=GRAY, alpha=0.7)
    ax3.text(-1.87, 0.98, "time ↓", size=10, color=GRAY)
    ax3.text(0.09, 0.115, "area × 3", size=10, color=GRAY)
    ax3.text(-1.61, 1.86, "−", color=ORANGE, size=18)
    ax3.text(1.29, 1.86, "+", color=CYAN, size=18)
    ax3.axis("off")
    for j, (number, caption) in enumerate(
        [
            (f"{np.degrees(alpha):+.2f}°", "Spurious turn over 50 periods"),
            (f"+{np.degrees(events[0] - 2 * pi):.2f}°", "Turn per radial period"),
            (
                f"{data.pressure[-1].min():.2f}   /   +{data.pressure[-1].max():.2f}",
                "Reflected and transmitted pressure",
            ),
        ]
    ):
        fig.text(
            0.04 + 0.316 * j,
            0.103,
            number.replace("-", "−"),
            font="DejaVu Sans Mono",
            size=20,
            color=ORANGE,
        )
        fig.text(0.04 + 0.316 * j, 0.052, caption, size=11, color=GRAY)
    fig.savefig(OUT / "experiments.png", dpi=144)
    plt.close(fig)


def convergence():
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), facecolor=MILK)
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.23, top=0.74, wspace=0.32)
    fig.text(0.033, 0.88, "Halve the step. Measure the error again.", size=21, weight="bold")
    result = report()
    for ax, entries, title, unit in zip(
        axes,
        [
            [("verlet", "one_period_closure", "Verlet"), ("rk4", "one_period_closure", "RK4")],
            [("schwarzschild", "precession_error_rad", "RK4")],
            [("duct", "relative_pressure_error", "Leapfrog")],
        ],
        ["Orbit closure error  /  a", "Precession error  /  rad", "Relative pressure error"],
        ["Steps per period", "Angular step  /  rad", "Cells"],
        strict=True,
    ):
        ax.set_facecolor(MILK)
        for j, (key, col, method) in enumerate(entries):
            rows = result[key][col]
            ax.semilogy(
                range(4),
                [r["error"] for r in rows],
                color=["#006E65", "#B03C0A"][j],
                lw=2,
                marker="o",
                label=f"{method}    p ≈ {rows[-1]['order']:.2f}",
            )
        ax.set_xticks(range(4), [str(r["resolution"]) for r in rows])
        ax.tick_params(length=0, labelsize=10, pad=6)
        ax.minorticks_off()
        ax.grid(axis="y", lw=0.5, alpha=0.6)
        ax.spines[:].set_visible(False)
        ax.set_xlabel(unit, labelpad=6)
        ax.set_title(title, loc="left", size=13, pad=10)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.savefig(OUT / "convergence.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    overview()
    convergence()
