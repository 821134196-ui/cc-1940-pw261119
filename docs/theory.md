# Theory: model, discretisation and solver

## 1. Physical model

We model a flat membrane of thickness $L$ between two well-mixed baths. The
x-axis runs across the film, $x\in[0,1]$ in normalised units, with the actual
coordinate $\hat x = Lx$.

Each species $i$ has charge number $z_i$ (a real number, so $z_i=0$ is a
neutral solute) and diffusivity $D_i$. Its steady flux is the Nernst–Planck
flux

$$
J_i = -D_i\left(\frac{dc_i}{d\hat x} + z_i c_i \frac{d\phi}{d\hat x}\right),
$$

and the steady state requires $\nabla\cdot J_i = 0$, i.e. $J_i$ is uniform
across the film. The potential obeys Poisson's equation

$$
-\frac{d}{d\hat x}\left(\varepsilon \frac{d\phi}{d\hat x}\right)
   = F\sum_i z_i c_i .
$$

At the walls the membrane concentration sits in local equilibrium with the
bath: $c_i(0) = K_i(0)\,c_i^{L}$ and $c_i(1)=K_i(1)\,c_i^{R}$, where $K_i(x)$
is the membrane partition coefficient. The wall potentials are the applied
electrodes: $\phi(0)=0$, $\phi(1)=V$.

### Partition coefficients and the activity unknown

$K_i(x)$ is piecewise constant with jumps at fixed breakpoints. Because
$c=K a$ with a continuous activity $a$ is the correct equilibrium statement
(donor/acceptor activities equilibrate, concentrations need not), we solve for
the *activity*

$$
c_i(x) = K_i(x)\,c_{\text{ref}}\,a_i(x), \qquad a_i \text{ continuous for } x\in(0,1),
$$

with $c_{\text{ref}} = \max(\text{bath concentrations})$. The boundary values
are $a_i(0)=c_i^L/c_{\text{ref}}$, $a_i(1)=c_i^R/c_{\text{ref}}$ — the wall
value of $K$ absorbs the partition jump at the boundary.

The unknown vector at every node is $(a_1,\dots,a_S,\psi)$ with the
dimensionless potential $\psi=\phi/V_T$, $V_T = RT/F \approx 25.69$ mV at
25 °C. This choice makes the Boltzmann factors $\exp(-z_i\psi)$ O(1) and keeps
the activity of every species at a comparable scale even when the partition
coefficients differ by orders of magnitude.

### Scaled equations

With $J_i = D_i c_{\text{ref}}/L \;\tilde J_i$ and $q=\sum_i z_i K_i a_i$ the
continuity equation between faces $j-1$ and $j$ is

$$
\frac{\tilde J_{i,j}-\tilde J_{i,j-1}}{h_j} = 0 ,
$$

and Poisson is

$$
\frac{1}{L^2}\frac{d^2\psi}{dx^2} + \frac{F^2 c_{\text{ref}}}{\varepsilon V_T} q = 0
\quad\Longleftrightarrow\quad
\frac{d^2\psi}{dx^2} + \Lambda\, q = 0,
\qquad
\Lambda = \frac{F^2 c_{\text{ref}} L^2}{\varepsilon V_T}.
$$

$\Lambda$ is $(L/\lambda_D)^2$ in units where the reference Debye length is
$\lambda_D = \sqrt{\varepsilon V_T/(F^2c_{\text{ref}})}$ (the solver uses the
largest membrane concentration, $c_{\text{ref}}\max K$, so $\Lambda$ reflects
the thinnest layer in the problem).

## 2. Discretisation

### Scharfetter–Gummel flux

On face $j+\tfrac12$ between nodes $j$ and $j+1$, with
$d = z_i(\psi_{j+1}-\psi_j)$ and $h$ the face width,

$$
\tilde J_{i,j+1/2} =
K_{i,f}\left[
B(d)\,a_{i,j} - B(-d)\,a_{i,j+1}
\right]\frac{1}{h},
\qquad
B(x) = \frac{x}{e^x-1}.
$$

This is exact for a constant field and is **unconditionally positive**: for
any $d$ the two coefficients $B(d)$ and $B(-d)$ are non-negative, so a positive
state can never produce a negative concentration. The identity
$B(-d)=d+B(d)$ lets the implementation evaluate one Bernoulli per face:

$$
\tilde J_{i,j+1/2} = K_{i,f}\left[B(d)(a_j-a_{j+1}) - d\,a_{j+1}\right]/h .
$$

`pnp_api/bernoulli.py` evaluates $B$ from a Taylor series near 0 and from a
clipped `expm1` form elsewhere (with correct limits for $|x|>700$); the
analytical derivative is used in the Jacobian.

### Continuous activity across a partition jump

Breakpoints are placed **on nodes** by the mesh builder, so a jump lies between
two nodes and never inside a face. The SG flux then uses the face value
$K_f$ (the segment containing the face midpoint) and the activity, which is
the continuous unknown — no special interface condition is needed. For a
neutral species this makes the discrete flux the *exact* solution of the
piecewise-constant problem for any mesh.

### Poisson

Poisson is discretised on the same nodes with a finite-volume charge. Each
node owns a control volume that may straddle a partition breakpoint; $K$ is
integrated exactly over the volume, so the cell charge density is exact even
at the interface nodes. The Poisson residual is scaled by
$\max(\Lambda,1)$ and by the local volume so that both terms remain O(1)
regardless of the Debye length.

### Mesh

A symmetric tanh grading places nodes densely at both walls, with wall spacing
targeting `points_per_debye` nodes per Debye length
(`pnp_api/mesh.py`). The grading strength is found by bisection on the exact
first-cell spacing. If the required ratio is beyond what the node count allows
(e.g. 1e-7 with 100k nodes), the mesh degrades to uniform and the solver
records `debye_resolved = False` plus a message instead of silently returning
an unresolved profile. Partition breakpoints are inserted afterwards, keeping
the node count fixed.

## 3. Nonlinear solver

### Initial guess

Activities are first interpolated linearly between the bath values. For the
charged species, a per-node scalar Newton then solves the local
electroneutrality condition

$$
\sum_i z_i K_i(x) a_i(x)\,e^{-z_i\psi} = 0
$$

for a local $\psi$, giving the Donnan equilibrium of a neutral bulk. A uniform
field $\psi = Vx$ is superimposed, and the wall rows get the exact Dirichlet
data. This guess is already consistent to O(1) in the bulk even for partition
ratios of 1e4, which is what makes the stiff cases tractable.

### Newton with row equilibration

The residual has two blocks with radically different natural sizes: continuity
rows are $\sim K\,\Delta a/(D h)$ while Poisson rows carry the factor
$\Lambda\sim (L/\lambda_D)^2$, which can be $10^{10}$. An unweighted
max-norm line search is then dominated by the Poisson block and rejects steps
that reduce every block's relative error — in practice Newton stalls in the
Donnan layer with the residual at $10^{-7}$.

The solver therefore equilibrates rows: with $D_r = \max_j |J_{rj}|$ it solves

$$
(D^{-1}J)\,\Delta X = -D^{-1}R
$$

and monitors $\|D^{-1}R\|_\infty$. This is a left preconditioner: the Newton
root is unchanged, the banded solve costs the same, and the line-search
predicate becomes a genuine relative-error measure. In the tests it converges
the equal-bath, $K=(1,0.1)$ case in 3 iterations where the raw form stalled.

The Armijo search additionally caps the potential update at one thermal
voltage per step (`max_potential_step=1`) and uses a per-node trust region in
activity units. If the banded solve is singular or the line search fails, a
Tikhonov-regularised step is tried once before giving up.

### Continuation

`solve()` starts at $V=0$ and ramps the applied voltage in stages of at most
4 $V_T$, adding the increment to the whole potential profile rather than only
to the boundary (otherwise the interior field and the Dirichlet value disagree
by the whole stage size). If any stage fails, the solver retries with a
partition-contrast homotopy $K(t)=(1-t)+tK$ from a neutral membrane.

The Jacobian is analytic and is verified against finite differences in
`tests/test_solver.py` (relative error ~1e-7).

## 4. Acceptance regimes

### 4.1 Zero-valence ions (零价离子)

A species with $z_i=0$ decouples: its SG flux reduces to the exact Fick flux,
it contributes nothing to the Poisson charge, and it cannot carry current.
Tests assert that

* adding a neutral tracer changes neither the charged fluxes nor $\psi$
  (`test_zero_valence_ion_does_not_disturb_the_electric_field`),
* a neutral species with a partition jump and equal baths carries zero flux, and
  with a concentration difference carries the exact series-resistance Fick flux
  $J = D\,c_{\text{ref}}\Delta a \big/ \big(L\!\int dx/K\big)$
  (`test_zero_valence_ion_obeys_fick_with_partition_jump`),
* a problem with only neutral species has $\psi\equiv0$
  (`test_zero_valence_only_problem_is_pure_diffusion`).

### 4.2 Abrupt partition-coefficient jumps (膜分配系数突变)

The activity is continuous across a jump while the concentration jumps by the
coefficient ratio. Tests verify flux conservation to $<10^{-6}$ across jumps
spanning $10$ to $10^{-4}$, continuity of $a$ at the interface node, the
concentration ratio $c_-/c_+ = K_+/K_-$ between pure cells, and the analytic
Donnan potential $\psi = \tfrac12\ln(K_a/K_b)$ for a two-ion membrane with
asymmetric coefficients. The report records the breakpoint coefficients, so a
reviewer can re-derive the interface condition.

### 4.3 Identical baths (两侧同浓度)

With equal baths and $V=0$ the flux is zero and $\psi\equiv0$ to machine
precision. With a finite bias the film must still carry the same steady flux
on every face even when the partition coefficients differ. Tests check the
flux directions dictated by the field, flux conservation, and that reversing
the bias reverses the flux and the potential.

### 4.4 Electroneutrality at very low concentration (极低浓度下的电中性精度)

The Debye length grows as $c^{-1/2}$; at $10^{-6}$ M in a 100 µm film
$\lambda_D \sim 0.3$ µm, and at $10^{-9}$ M it exceeds the film entirely. The
report therefore measures neutrality only in the **central half** of the film
(`interior_neutrality_error`, margin 0.25): the wall-adjacent Debye layers
carry real net charge even at equilibrium, so a global maximum would flag a
perfectly consistent solution. Tests cover $10^{-5}$–$10^{-7}$ M (interior
error $\le 10^{-4}$), verify the error decreases under refinement, and check
that when $\lambda_D > L$ the report raises the Debye flag rather than
pretending the layer is resolved.

## 5. Derived quantities

`pnp_api/analysis.py` derives, from the solved profile:

| Quantity | Definition |
| --- | --- |
| charge current | $I = F\sum_i z_i J_i$ |
| transference number | $t_i = z_i J_i / \sum_j z_j J_j$ |
| area-specific resistance | $R_i = \|V\|/\|J_i\|$ |
| flux spread | $\mathrm{std}_\text{faces}(J_i)/\|J_i\|$ |
| neutrality profile | $\|\sum z_ic_i\| / \sum \|z_i\|c_i$ |

The transference numbers sum to one by construction and are reported to the
supplier as the answer to "how much of the current does each ion carry".
