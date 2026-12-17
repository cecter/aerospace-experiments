# Methods and checks

[Back to the experiments](../README.md)

## 1. Kepler orbit

Use the semi-major axis $a$ as the unit of length and $\sqrt{a^3/\mu}$ as the unit of time, where $\mu$ is the gravitational parameter. In these units the equation of motion and periapsis initial data are

$$
\ddot{\mathbf r} = -\frac{\mathbf r}{|\mathbf r|^3},
\qquad
\mathbf r_0=(1-e,0),
\qquad
\mathbf v_0=\left(0,\sqrt{\frac{1+e}{1-e}}\right).
$$

The exact solution has period $2\pi$, specific orbital energy $-1/2$ and specific angular momentum $\sqrt{1-e^2}$. The initial speed follows by substituting the periapsis distance into the energy equation.

The [solver](../aerospace/kepler.py) integrates positions and velocities together. Velocity Verlet advances the velocity by half a step, drifts the position with the intermediate velocity, then completes the kick using the new acceleration. In an inverse-square field each kick is radial, so it leaves angular momentum unchanged. The drift does too, because it adds a vector parallel to the current velocity. This is why the angular momentum test alone cannot tell you whether the ellipse rotated.

For the orientation diagnostic, use the eccentricity vector

$$
\mathbf e = \mathbf v \times (\mathbf r \times \mathbf v)
- \frac{\mathbf r}{|\mathbf r|}.
$$

The vector points toward periapsis. Its angle is unwrapped before taking the final value, so a crossing of the angular branch cut is continuous. A circle has no distinguished periapsis. The diagnostic rejects eccentricity norms below $10^{-12}$ and becomes ill-conditioned as the norm approaches zero. See [orbital elements from a state vector](https://orbital-mechanics.space/classical-orbital-elements/orbital-elements-and-the-state-vector).

**Convergence check.** After one nominal period, compute $\lVert\mathbf r(2\pi)-\mathbf r_0\rVert_2$. This diagnostic sees both phase and orientation error. The longer experiment reports rotation after 50 nominal periods. For high eccentricity, refine the step until the fast passage through periapsis is resolved. The code has no adaptive stepping or collision handling.

## 2. Schwarzschild geodesic

Use gravitational units $G=c=M=1$ and a massive test particle on an equatorial geodesic. The length unit is $GM/c^2$. The horizon is at $r=2$. Let $L$ be the angular momentum per unit rest mass, $E$ the energy per unit rest mass and $u=1/r$. Eliminating proper time from the radial first integral gives

$$
\left(\frac{du}{d\phi}\right)^2 =
\frac{E^2-1}{L^2} + \frac{2u}{L^2} - u^2 + 2u^3.
$$

Differentiate with respect to azimuth and extend continuously through the turning points. This gives $u'' + u = 1/L^2 + 3u^2$. For turning radii $p/(1+e)$ and $p/(1-e)$, setting the right side of the first integral to zero at both radii yields $L^2=p^2/(p-3-e^2)$. The scaled coordinate $y=pu$ keeps the solution near unity over a wide range of orbital sizes.

$$
y'' = 1-y+\frac{3y^2-3-e^2}{p},
\qquad y(0)=1+e,
\qquad y'(0)=0.
$$

**Event detection.** The [integrator](../aerospace/schwarzschild.py) evolves $y$ and $y'$ in azimuth with RK4. A positive-to-negative zero of $y'$ marks a maximum of $y$ and hence a minimum of radius. Interpolate $y'$ over the bracketing step using its endpoint values and endpoint derivatives $y''$. On the normalized interval, scale both derivatives by the step length. Bisect the resulting cubic. This avoids snapping the measured angle to the nearest sample.

**Independent check.** Write the same radius as $r=p/(1+e\cos\chi)$, where the relativistic anomaly $\chi$ advances exactly $2\pi$ over one radial cycle. The orbital advance in excess of a full revolution is

$$
\Delta\phi = \int_0^{2\pi}
\left[\left(1-\frac{6+2e\cos\chi}{p}\right)^{-1/2} -1\right]\,d\chi.
$$

This follows from the Darwin parametrization in [Eqs. 4.1–4.3 of arXiv:2008.10622](https://arxiv.org/pdf/2008.10622#page=12). Evaluate the integral with a periodic trapezoid rule. Setting $q=(6+2e\cos\chi)/p$ and $s=\sqrt{1-q}$, evaluate the integrand as $q/[s(1+s)]$ to avoid subtracting nearly equal numbers far from the source. The first term of the binomial expansion integrates to $6\pi/p$.

The trajectory and quadrature use different independent variables. They share the physical model, so agreement verifies numerical implementation without testing the model against observations. The code covers eccentric, stable bound orbits with $0<e<1$ and $p>6+2e$. Near that boundary the radial period in azimuth grows and the integrand sharpens. Reduce the integration step and double the quadrature resolution independently. The default tolerances were tested away from that boundary.

## 3. Duct acoustics

Assume a uniform fluid at rest. Scale density and sound speed to unity. Let $P$ denote acoustic pressure, $v$ axial particle velocity and $A$ the area of the duct, with inlet area 1 and outlet area $k$. The linear equations are

$$
A\,\partial_t P = -\partial_x(Av),
\qquad \partial_t v = -\partial_x P.
$$

The domain is $[-2,2]$, the step is at zero and the walls have zero volume flux. Launch a compact right-going wave centered at $-1$. Its profile $F(s)$ is $\cos^4(\pi s/0.6)$ for $|s|<0.3$ and zero outside. The envelope and its first three derivatives vanish at the edges.

Pressure and volume flux are continuous at the junction. A right-going plane wave satisfies $v=P$ and a left-going wave satisfies $v=-P$. With incident amplitude one, those conditions give $1+R=T$ and $1-R=kT$. Hence

$$
R=\frac{1-k}{1+k},\qquad T=\frac{2}{1+k},\qquad R^2+kT^2=1.
$$

The last identity expresses conservation of integrated energy for the three traveling pulses. See the [area discontinuity derivation, slides 17–19](https://ecs.syr.edu/faculty/zigunov/teaching/MAE600_Acoustics/files/06%20-%20Surface%20Reflection%20and%20Transmission.pdf#page=17). A real duct can excite higher transverse modes and dissipate energy at the junction. This one-dimensional model neglects both effects.

Before a scattered front reaches an end wall, the reference pressure upstream is $F(x+1-t)+R F(x-1+t)$ and downstream it is $T F(x+1-t)$. The solver limits the run to $t\leq 2.7$, including first wall contact.

### Discrete scheme

Place $P$ at integer nodes and $v$ halfway between nodes. Use an even cell count so the step coincides with a pressure node. A node's control volume is $V_i=\Delta x (A_{i-1/2}+A_{i+1/2})/2$, with half volumes at the ends. Start $v$ at time $-\Delta t/2$ using the exact incoming wave. The [time step](../aerospace/duct.py) is

$$
v_{i+1/2}^{n+1/2}=v_{i+1/2}^{n-1/2}
-\frac{\Delta t}{\Delta x}(P_{i+1}^{n}-P_i^n),
$$

$$
P_i^{n+1}=P_i^n-\frac{\Delta t}{V_i}
\left[(Av)_{i+1/2}^{n+1/2}-(Av)_{i-1/2}^{n+1/2}\right].
$$

Choose a Courant number $\Delta t/\Delta x\leq 1$. The solver rounds the number of steps up to hit the requested final time exactly. The reported convergence sequence uses 0.8 at every resolution. The scheme stores the full space–time history for plotting, so doubling the cell count roughly quadruples storage.

**Two independent diagnostics.** First compare the final pressure array against the exact traveling waves in the relative Euclidean norm. Then track the staggered invariant

$$
\mathcal E^n = \frac12\sum_i V_i(P_i^n)^2
+\frac{\Delta x}{2}\sum_j A_j v_j^{n-1/2}v_j^{n+1/2}.
$$

Here $i$ indexes pressure nodes and $j$ indexes velocity faces. Subtract the expression at two successive times and substitute the updates. Interior flux terms cancel by summation by parts, and the wall terms vanish. This conservation check is sensitive to errors in interface weighting. The waveform error also detects dispersion, which can persist even when the invariant is constant.
