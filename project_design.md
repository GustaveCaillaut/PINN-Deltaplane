# PINN + Unreal Engine project: real-time aerodynamics of a 2D hang glider

> This is the initial design document written at the start of the project. It describes the planned approach; the final implementation (supervised XFOIL `Cp` surrogate) is summarized in the [README](README.md).

## 1. General idea

The project consists in building an interactive demo in Unreal Engine where a 2D character/hang glider is subject to realistic or semi-realistic aerodynamic forces. The goal is not to do industrial CFD, but to build a consistent pipeline:

```text
simple physical model
    ↓
supervised neural network
    ↓
offline fluid PINN
    ↓
aerodynamic force extraction
    ↓
runtime neural model in Unreal
```

The main idea is to use a **PINN** to approximate the flow around a simplified hang-glider shape, then transfer this information into a model that can be used in real time in Unreal.

The hang glider is assumed to move in 2D in a vertical plane. The player controls its pitch, and the motion then results from physical forces: gravity, lift and drag.

---

## 2. Why such a project?

The starting point is the following: in a game engine, we do not want to solve Navier–Stokes in real time. It is too expensive, too unstable, and not suited to a 60 FPS gameplay loop.

Real-time games and simulators normally use reduced models:

$$
L = \frac12 \rho U^2 S C_L
$$

$$
D = \frac12 \rho U^2 S C_D
$$

where:
- $L$ is the lift;
- $D$ is the drag;
- $\rho$ is the air density;
- $U$ is the relative air/hang-glider velocity;
- $S$ is a reference area;
- $C_L$ and $C_D$ are the lift and drag coefficients.

In a first model, these coefficients mainly depend on the angle of attack:

$$
C_L = C_L(\alpha)
$$

$$
C_D = C_D(\alpha)
$$

The problem is that if we stop there, the project does not really contain a PINN. We would simply have an empirical aerodynamic model, possibly replaced by an MLP.

The goal is therefore to go further: use a PINN to learn a **local flow field** around the hang glider, then extract or distill the resulting forces.

---

## 3. Invariance used: the hang-glider frame

An important difficulty is that the hang glider moves in the world. If we tried to learn a flow field in Unreal's global coordinates, the model would quickly become unusable: it would have to learn every possible position and orientation.

We therefore exploit a physical invariance: the flow does not depend on the absolute position of the object, but on the relative flow around it.

We work in the **local frame of the hang glider**.

At each Unreal tick:
1. get the hang glider's velocity;
2. compute the velocity relative to the air;
3. express this velocity in the hang glider's local frame;
4. deduce:
   - its magnitude $U$;
   - the angle of attack $\alpha$.

The local problem becomes:

$$
(x,y,U,\alpha) \mapsto (u,v,p)
$$

where:
- $(x,y)$ are the local coordinates around the hang glider;
- $U$ is the relative velocity;
- $\alpha$ is the angle of attack;
- $u,v$ are the components of the fluid velocity field;
- $p$ is the pressure.

This formulation lets the hang glider move freely in Unreal while using a fixed local model.

---

## 4. Chosen geometry

For simplicity, we do not model a real 3D hang glider.

We start from a fixed 2D shape, for example a triangle that is slightly thick at the back and pointed at the front:

```text
        front tip
             /\
            /  \
 back      /____\   thick back
```

This geometry is expressed in the hang glider's local frame.

Its surface can be discretized into points:

$$
s_i
$$

with, for each point:
- its local position;
- its outward normal;
- a length weight $\Delta s_i$.

This discretization will later be used to integrate local forces.

---

## 5. Step 0 — Analytical model in Unreal, no network

### Goal

Check that the basic physics works in Unreal.

Before doing any neural network or PINN, the hang glider must fly with a simple law.

### Model

We compute:

$$
L = \frac12 \rho U^2 S C_L(\alpha)
$$

$$
D = \frac12 \rho U^2 S C_D(\alpha)
$$

with for example:

$$
C_L(\alpha)
=
C_{L,\max}
\tanh \left(
\frac{C_{L,\alpha}\alpha}{C_{L,\max}}
\right)
$$

and:

$$
C_D(\alpha)
=
C_{D0}
+
k C_L(\alpha)^2
+
C_{D,\text{flat}}\sin^2(\alpha)
$$

This law is simple but credible:
- $C_L$ is roughly linear near $\alpha=0$;
- $C_L$ saturates to avoid absurd values;
- $C_D$ increases when the angle of attack becomes large;
- the forces do scale with $U^2$.

### Starting parameters

A first set of reasonable values:

```text
rho       = 1.225   kg/m^3
mass      = 90      kg
wing_area = 14      m^2

CL_slope  = 4.5
CL_max    = 1.2
CD0       = 0.08
k         = 0.08
CD_flat   = 0.8
```

With $U \approx 10\ \text{m/s}$, the dynamic pressure multiplied by a 14 m² area gives an order of magnitude close to the weight of a human + hang glider. This is therefore consistent for a first simulation.

### Unreal note

Unreal works in centimeters. We can keep the default gravity:

$$
g = 980 \ \text{cm/s}^2
$$

but convert the velocity to m/s for the aerodynamic formulas:

$$
U_m = \frac{U_{cm}}{100}
$$

Then convert the acceleration back to cm/s²:

$$
a_{cm/s^2} = 100 \frac{F_N}{m}
$$

### Expected result

The player controls the pitch:
- diving increases speed;
- pitching up increases the angle of attack;
- a reasonable angle produces lift;
- too steep an angle produces a lot of drag;
- at low speed, the hang glider falls.

This step validates the physical gameplay.

---

## 6. Step 1 — Simple supervised global MLP

### Goal

Test the neural network → Unreal pipeline.

We train a small MLP:

$$
g_0(U,\alpha) \mapsto (C_L,C_D)
$$

on the coefficients generated by the analytical formulas of step 0.

This step is not yet a real PINN. It mainly validates:
- training in Python;
- model export;
- import into Unreal;
- runtime inference;
- using the network output to apply forces.

### Why include $U$?

In the simple analytical model, $C_L$ and $C_D$ can depend on $\alpha$ only. The speed dependence is already accounted for by the $U^2$ factor in the forces.

However, to prepare the next steps, we can already give the network both inputs:

$$
(U,\alpha)
$$

Even if the initial target barely depends on $U$, this keeps the same interface as the following models.

### Limitation

This step is mostly technical. It does not yet scientifically justify the use of a PINN.

---

## 7. Reminder: Navier–Stokes and the role of $u,v,p$

In 2D, the fluid velocity field is:

$$
\mathbf u(x,y) = (u(x,y), v(x,y))
$$

where:
- $u$ is the horizontal component of the fluid velocity;
- $v$ is the vertical component.

The pressure is:

$$
p(x,y)
$$

For a steady incompressible fluid:

$$
u u_x + v u_y
=
-p_x + \nu (u_{xx}+u_{yy})
$$

$$
u v_x + v v_y
=
-p_y + \nu (v_{xx}+v_{yy})
$$

and incompressibility:

$$
u_x + v_y = 0
$$

These equations are local: they hold at every point of the fluid domain.

### Where does $\alpha$ come in?

$\alpha$ is not a spatial coordinate. It is a parameter of the boundary conditions.

Far from the hang glider, the fluid arrives with a velocity whose direction is set by the angle of attack:

$$
\mathbf U_\infty
=
U(\cos \alpha, \sin \alpha)
$$

Changing $\alpha$ therefore changes how the fluid flows around the object.

### Where does $U$ come in?

The velocity $U$ affects the dynamic pressure and the Reynolds number:

$$
Re = \frac{\rho U L}{\mu}
$$

If the PINN did not depend on $U$, it could only represent a flow at one reference speed. In particular, integrating the pressure from such a PINN would not automatically recover the $U^2$ law.

This is why the final PINN must take $U$ as input:

$$
f(x,y,U,\alpha) \mapsto (u,v,p)
$$

---

## 8. Step 2 — Offline fluid PINN

### Goal

Build the actual PINN part of the project.

The network:

$$
f_\theta(x,y,U,\alpha) \mapsto (u,v,p)
$$

learns the local flow field around the triangular hang-glider shape.

### Physics loss

We enforce the Navier–Stokes residuals:

$$
R_x =
u u_x + v u_y
+
p_x
-
\nu (u_{xx}+u_{yy})
$$

$$
R_y =
u v_x + v v_y
+
p_y
-
\nu (v_{xx}+v_{yy})
$$

and:

$$
R_c = u_x + v_y
$$

The PDE loss can be:

$$
\mathcal L_{PDE}
=
\mathbb E[
R_x^2 + R_y^2 + R_c^2
]
$$

### Boundary conditions

We add boundary losses.

#### Far field / inflow

Far from the hang glider:

$$
(u,v)
\approx
U(\cos\alpha,\sin\alpha)
$$

#### Hang-glider surface

On the surface, for a viscous no-slip model:

$$
(u,v) = (0,0)
$$

in the object's frame.

#### Reference pressure

Pressure is only defined up to a constant. We fix for example:

$$
p(x_{ref},y_{ref}) = 0
$$

or a zero mean pressure over a reference region.

### Important note

The PINN is trained offline in Python. It does not need to run directly in Unreal in the first version.

---

## 9. Step 3 — Extracting forces from the PINN

Once $f$ is trained, aerodynamic forces can be extracted.

The fluid force on the object's surface comes from the stress tensor:

$$
\sigma =
-pI
+
\mu(\nabla \mathbf u + \nabla \mathbf u^T)
$$

The local traction on the surface is:

$$
\mathbf t(s,U,\alpha)
=
\sigma \mathbf n
$$

where:
- $s$ is a position on the surface;
- $\mathbf n$ is the outward normal.

The total force is:

$$
\mathbf F(U,\alpha)
=
\int_{\partial \Omega}
\mathbf t(s,U,\alpha)\,ds
$$

In practice, with surface points:

$$
\mathbf F(U,\alpha)
\approx
\sum_i
\mathbf t(s_i,U,\alpha)\Delta s_i
$$

### Important subtlety: gradients and drag

Pressure alone gives:

$$
\mathbf F_p
=
-\int_{\partial\Omega}
p \mathbf n\,ds
$$

This pressure force already gives a large part of the lift and part of the pressure drag.

But viscous drag depends on the velocity gradients:

$$
\mu(\nabla \mathbf u + \nabla \mathbf u^T)
$$

During offline extraction this is not a problem: the PINN's autodiff in Python can compute the gradients.

In Unreal, however, computing these gradients at runtime would be much more complicated. Hence the interest of not running this full step directly in Unreal.

---

## 10. Step 4 — Global MLP distilled from the PINN

### Goal

Have a fast runtime model.

From the PINN, we generate a dataset:

$$
(U_i,\alpha_i)
\mapsto
(C_{L,i},C_{D,i})
$$

where the coefficients come from integrating the stresses extracted from the PINN field.

We then train a model:

$$
g_1(U,\alpha)\mapsto(C_L,C_D)
$$

This model is used in Unreal.

### Interpretation

The PINN acts as an offline physics teacher.

The MLP $g_1$ is an ultra-fast runtime student.

```text
PINN f
    ↓
u,v,p fields
    ↓
surface integration
    ↓
CL/CD dataset
    ↓
MLP g1
    ↓
Unreal runtime
```

### Advantage

This step is very robust:
- lightweight runtime;
- no gradients in Unreal;
- easy export;
- forces simple to apply.

### Limitation

All the aerodynamics is reduced to two global coefficients. It is efficient, but the spatial distribution of forces is lost.

---

## 11. Step 5 — Local surface student: $h(s,U,\alpha)$

### Motivation

The global model:

$$
g_1(U,\alpha)\mapsto(C_L,C_D)
$$

is practical, but it discards all spatial information.

A more interesting version is to learn the local traction on the surface:

$$
h(s,U,\alpha)\mapsto \mathbf t(s)
$$

where $\mathbf t(s)$ is the local force per unit length exerted by the fluid on the surface.

In Unreal, we sample the hang-glider surface at $N$ points:

```text
s_1, s_2, ..., s_N
```

and evaluate:

$$
h(s_i,U,\alpha)
$$

Then sum:

$$
\mathbf F
\approx
\sum_i
h(s_i,U,\alpha)\Delta s_i
$$

and the moment can also be computed naturally:

$$
M
\approx
\sum_i
\mathbf r_i \times
h(s_i,U,\alpha)\Delta s_i
$$

### Why is it more interesting?

Because we no longer predict just two global numbers.

We predict a force distribution over the object:
- more interpretable;
- closer to a CFD integration;
- allows visualizing force regions;
- allows computing torques naturally;
- preserves a spatial structure.

### How to train $h$?

We use the offline PINN.

For each configuration $(U,\alpha)$, we compute:

$$
\mathbf t_f(s,U,\alpha)
$$

from:

$$
\sigma =
-pI + \mu(\nabla \mathbf u+\nabla \mathbf u^T)
$$

then train:

$$
\mathcal L_h
=
\frac1N
\sum_i
\left\|
h(s_i,U_i,\alpha_i)
-
\mathbf t_f(s_i,U_i,\alpha_i)
\right\|^2
$$

So $h$ is a compressed version of the PINN for runtime.

### Interpretation

```text
PINN f:
(x,y,U,alpha) -> u,v,p

offline:
autodiff + stresses -> t(s,U,alpha)

runtime student:
h(s,U,alpha) -> t(s)

Unreal:
sum of tractions -> force + moment
```

The PINN does not run directly in Unreal, but its physics is absorbed into $h$.

This is probably the most elegant version of the project if time allows.

---

## 12. Step 6 — Flow field visualization

As a bonus, the PINN $f$ can be used to produce a local visualization around the hang glider:

$$
f(x,y,U,\alpha)\mapsto(u,v,p)
$$

In Unreal, a small local grid around the hang glider can be sampled:
- every few frames;
- or at low resolution;
- or only for particles.

We can display:
- velocity arrows;
- streamlines;
- advected particles;
- a pressure heatmap;
- local tractions on the surface.

This part is not essential for the player's dynamics, but it makes the demo much more visual.

---

## 13. Discussion: PINN vs classical CFD

An important point is not to oversell PINNs.

To solve a single flow simulation accurately, a classical CFD solver is generally:
- more robust;
- more accurate;
- more mature;
- more efficient, with no training required.

The PINN is not chosen because it would always be better than CFD.

It is interesting here because it provides a representation that is:
- continuous;
- compact;
- differentiable;
- parametric in $U$ and $\alpha$;
- easy to distill into a runtime model.

A classical CFD solver would rather give:

```text
(U1, alpha1) -> simulation 1
(U2, alpha2) -> simulation 2
(U3, alpha3) -> simulation 3
...
```

The PINN directly learns a family of solutions:

$$
(x,y,U,\alpha)\mapsto(u,v,p)
$$

This then makes it possible to:
- query the field at any point;
- extract forces for continuous values of $U,\alpha$;
- distill the behavior into a smaller network;
- visualize a local flow field.

The honest framing of the project is therefore:

> We do not claim to replace industrial CFD. We explore how a PINN can serve as a compact neural representation of a local flow, then be compressed into models usable in real time in Unreal Engine.

---

## 14. Chosen progression

The chosen progression is deliberately incremental, so that the project remains presentable even if the last steps are not finished.

### Minimal version

```text
0. Analytical formulas in Unreal
1. Global MLP trained on these formulas
```

This version validates:
- the gameplay physics;
- the network → Unreal pipeline.

### Version with a real PINN component

```text
2. Offline PINN: (x,y,U,alpha) -> u,v,p
3. Offline extraction: PINN -> CL/CD
4. Distilled global MLP: (U,alpha) -> CL/CD
```

This version provides a real physics-informed part.

### Strong version

```text
5. Local student: (s,U,alpha) -> local traction
6. Flow field visualization
```

This version preserves the spatial structure of the forces and makes the project much more original.

---

## 15. Full pipeline summary

```text
Unreal prototype
---------------
Analytical CL/CD formula
    ↓
Lift/drag forces
    ↓
Playable hang glider


Simple MLP
----------
Analytical dataset
    ↓
g0(U,alpha) -> CL/CD
    ↓
Unreal export


Offline PINN
------------
f(x,y,U,alpha) -> u,v,p
    ↓
Navier-Stokes loss + boundary conditions
    ↓
Local flow field


Extraction
----------
f + autodiff
    ↓
pressure + velocity gradients
    ↓
local traction t(s,U,alpha)
    ↓
force, moment, CL/CD


Possible final runtime A
------------------------
g1(U,alpha) -> CL/CD
    ↓
Unreal forces


Possible final runtime B
------------------------
h(s,U,alpha) -> local traction
    ↓
sum over the surface
    ↓
Unreal force + moment


Visual bonus
------------
f(x,y,U,alpha) -> u,v,p
    ↓
arrows / particles / pressure / streamlines
```

---

## 16. What the report can tell

The project illustrates a progressive transition:

1. **Classical reduced physical model**  
   Use of the aerodynamic coefficients $C_L,C_D$.

2. **Simple neural surrogate**  
   Replacing the analytical model with an MLP.

3. **Fluid PINN**  
   Learning a field $(u,v,p)$ constrained by Navier–Stokes.

4. **Force extraction**  
   Computing surface stresses from the flow field.

5. **Runtime distillation**  
   Compressing the PINN into a lightweight model suited to real time.

6. **Game engine integration**  
   Applying the forces in Unreal to get interactive behavior.

The thesis of the project could be phrased as:

> Can a PINN be used as an intermediate physical representation of an aerodynamic flow, then distilled into models fast enough to drive an interactive object in Unreal Engine?

---

## 17. Points of attention

### Difficult PINN training

Navier–Stokes is hard for PINNs, especially with:
- high Reynolds number;
- separation;
- thin boundary layers;
- complex geometries;
- turbulence.

We will therefore stick to:
- 2D;
- steady flow;
- fixed geometry;
- low or moderate Reynolds number;
- reasonable ranges of $U,\alpha$.

### Viscous drag

The full drag requires the velocity gradients at the surface. These gradients will be computed offline with autodiff.

At runtime, we will avoid computing gradients in Unreal.

### Limited realism

The hang glider is 2D, rigid and simplified. The project aims at a credible physical demo, not a certifiable flight simulator.

### Fallbacks

If the full PINN is too hard:
- keep the analytical MLP;
- show a PINN on a simpler sub-problem;
- use pressure integration only;
- add an empirical drag;
- restrict the angle range.

---

## 18. Next practical step

The immediate next step is to finish step 0:

1. compute $U$ and $\alpha$ in Unreal;
2. apply the analytical $C_L,C_D$ law;
3. check that the hang glider flies correctly;
4. tune the physical parameters;
5. log the useful values:
   - $U$;
   - $\alpha$;
   - $C_L$;
   - $C_D$;
   - lift;
   - drag;
   - speed;
   - altitude.

Once the gameplay is stable, the first supervised MLP can be trained.
