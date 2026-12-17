# Aerospace experiments

**A simulated orbit turns through 27°. How much of that turn is real?**

In the first experiment, none of it. The exact Newtonian ellipse comes back to the same place with the same orientation. The simulation conserves angular momentum to machine precision and still gets the orientation wrong.

In the second experiment, the orbit *should* turn. Two independent calculations put the advance at about 151° per radial period. The third experiment takes the same habit of checking a simulation against a known answer into a different field, the acoustics of a duct.

![Three simulations. A drifting Newtonian ellipse, a precessing Schwarzschild orbit and a pressure pulse that splits at a change of duct area.](docs/experiments.png)

**[Can you measure a duct with an echo?](inverse-acoustics.ipynb)** Try the optional PyTorch and TensorFlow notebook. It includes recorded outputs, a test at a second microphone and a small neural network that fails outside its training range.

## Run the lab

Python 3.11 or newer and NumPy are enough for the simulations. From the repository root on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m aerospace
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. The command `python -m aerospace` prints a JSON report with the measurements and refinement tables. All inputs are synthetic. No data downloads or service accounts are needed.

To regenerate both figures locally, run

```sh
python -m pip install -e '.[plots]'
python -m aerospace.figures
```

## Three experiments

### 01 · How far can a good integrator drift?

[Planar orbit solver](aerospace/kepler.py) · [Derivation and diagnostics](docs/methods.md#1-kepler-orbit)

Start an ellipse of eccentricity 0.5 at its closest point to the focus. Follow the direction of the eccentricity vector through 50 nominal periods. With 128 equal time steps per period, velocity Verlet accumulates **−26.87°** of rotation and classical Runge–Kutta (RK4) accumulates **+0.085°**. Doubling the resolution brings the Verlet result down to −6.74°.

The two methods take different numbers of force evaluations. This comparison holds step size fixed. It says little about efficiency at equal cost.

### 02 · What does gravity actually predict?

[Schwarzschild solver](aerospace/schwarzschild.py) · [Derivation and diagnostics](docs/methods.md#2-schwarzschild-geodesic)

Integrate the trajectory of a massive test particle around a nonrotating black hole. Find its next closest approach by interpolating a zero crossing. Separately, calculate the angle by quadrature over a known radial cycle.

For semi-latus rectum $p = 12$ in gravitational radii and eccentricity $e = 0.4$, the numerical trajectory advances **150.83064275°** per radial period. Quadrature gives **150.83064231°**. The leading weak-field estimate gives just **90°**. Refining the numerical solver reduces its error, while the approximation remains poor this close to the source.

The figure traces eight radial cycles. The highlighted first cycle runs between the two orange dots. The coordinates represent the orbital plane, without lensing or photon travel times.

### 03 · Can two half-height waves carry all the incident energy?

[Duct solver](aerospace/duct.py) · [Derivation and diagnostics](docs/methods.md#3-duct-acoustics)

A plane pressure pulse travels into a duct with three times the inlet area. A staggered finite-volume scheme predicts peak pressures of **−0.49998** and **+0.49998** at 400 cells. The exact values are −0.5 and +0.5. The reflected wave carries 25% of the energy and the transmitted wave carries 75% because acoustic power depends on the duct area as well as the squared pressure.

## Inverse acoustics lab

[Open the executed notebook](inverse-acoustics.ipynb) · [Compare the gradient loops](aerospace/inverse.py) · [Inspect the neural network](aerospace/surrogate.py)

An echo can tell you how much wider a pipe becomes. The finite-volume solver generates synthetic pressures at two microphones. Only the upstream signal is used to estimate the outlet-to-inlet area ratio. The second microphone tests the predicted transmission.

![Simulated pressure at two microphones. The negative reflected wave is fitted on the left and the positive transmitted pulse is predicted on the right.](docs/echo.png)

### Reproduce the results

Use Python 3.12 in a separate environment. The core simulations above do not require either ML framework. The commands below use macOS or Linux.

```sh
python3.12 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -e '.[lab]'
python -m aerospace.inverse
python -m unittest discover -s tests -v
```

Open `inverse-acoustics.ipynb` in a notebook editor with the new virtual environment selected as its Python kernel. To use JupyterLab locally, run `python -m pip install jupyterlab` in that environment and then `python -m jupyter lab inverse-acoustics.ipynb`. For a single backend, use `python -m aerospace.inverse --backend torch` or `--backend tensorflow`.

### What to look for

With the default synthetic ratio of 3, a noise standard deviation of 0.03 and seed 17, the estimates are as follows. RMSE measures the downstream error in units of the incident pressure peak.

| Method | Estimated ratio | Downstream RMSE |
| --- | ---: | ---: |
| Equal-area starting guess | 1.0000 | 0.2355 |
| Analytical least squares | 3.0823 | 0.0321 |
| PyTorch, 100 updates | 3.0823 | 0.0321 |
| TensorFlow, 100 updates | 3.0823 | 0.0321 |

Both frameworks differentiate the analytical reflection model. The tests check their gradients against finite differences and compare the full training histories. The fit assumes a known pulse, wave speed and sensor locations. It does not establish performance on real data.

![One parameter converges to the least-squares result. A separate six-unit network underestimates wide ducts beyond its training interval.](docs/neural.png)

The second experiment gives a 19-parameter neural network **noiseless** reflection coefficients. Training covers area ratios from 0.5 to 4. The network estimates 2.98 for an unseen ratio of 3, then only 5.46 for a ratio of 10. This illustrates extrapolation error in this particular model. The known physical inverse remains the best choice for this idealized problem.

Try `python -m aerospace.inverse --ratio 0.5 --noise 0.01 --seed 42` to change the expansion into a contraction. At extreme ratios the inverse becomes sensitive to noise and gradient descent can require more steps. Check the algebraic reference before trusting the fit.

## What happens on a finer grid?

![Logarithmic error plots showing orders near two for Verlet and leapfrog and near four for RK4, measured between the two finest resolutions.](docs/convergence.png)

Each point uses the same physical end condition as the preceding one. The measured order is $\log_2(E_h/E_{h/2})$. An order of two means halving the step reduces the error by roughly four. Each plot uses a different error measure.

| Measurement | Coarse → fine | Observed order on the last pair |
| --- | --- | ---: |
| Verlet position error after one orbit | 128 → 1024 steps | 2.00 |
| RK4 position error after one orbit | 128 → 1024 steps | 4.11 |
| RK4 error in periapsis advance | 0.2 → 0.025 radians per step | 4.00 |
| Relative pressure error across the duct | 200 → 1600 cells | 2.00 |

## Try changing the physics

Turn the expansion into a contraction. Predict the sign of the reflection before running the code.

```python
from aerospace.duct import simulate

for area_ratio in (3.0, 1.0, 1 / 3):
    run = simulate(cells=800, ratio=area_ratio)
    # At t = 2, the pulse centers are x = -1 and x = +1.
    print(area_ratio, run.pressure[-1, [200, 600]].round(4))
```

Or move the relativistic orbit farther out and see where the weak-field approximation starts to work.

```python
from math import degrees, pi
from aerospace.schwarzschild import Geodesic

for p in (8, 12, 40, 400):
    g = Geodesic(p=p, e=0.4)
    _, _, events = g.integrate(step=0.01)
    print(p, degrees(events[0] - 2*pi), degrees(6*pi/p))
```

## Scope

These are educational numerical models. The orbit solvers omit radiation reaction, drag and third bodies. Duct acoustics assumes small disturbances, no mean flow and plane waves. The [method notes](docs/methods.md) describe coordinate choices, stability limits, references and failure modes. The [tests](tests/test_models.py) check conservation, analytical limits, event timing and convergence.

## License

[MIT](LICENSE) © 2026 Cecil Teran.
