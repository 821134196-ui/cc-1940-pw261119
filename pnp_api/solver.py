"""Coupled Poisson–Nernst–Planck solver (1-D, steady state).

Discretisation
--------------
* Unknowns at N nodes: the dimensionless activity ``a_i`` of every species and
  the dimensionless potential ``psi = phi / VT``.
* The physical concentration is ``c_i = K_i(x) * c_ref * a_i``.  The activity is
  continuous across internal partition-coefficient jumps (electrochemical
  equilibrium), while the concentration jumps.  Boundary activities equal the
  bath concentrations because at the wall ``c_mem = K_wall * c_bath``:
  ``a(0) = c_bath,L / c_ref`` and ``a(1) = c_bath,R / c_ref``.
* Fluxes use the Scharfetter–Gummel form, which is exact for constant fields
  and unconditionally positive:
      J_f = D K_f (B(d) a_j - B(-d) a_{j+1}) / h,   d = z (psi_{j+1}-psi_j)
  with ``K_f`` evaluated on the interval between the two nodes.  Breakpoints of
  the partition profile are placed *on nodes*, so for a neutral species the
  discrete flux is the exact solution for any mesh.
* Poisson is discretised on the same nodes with a finite-volume charge density
  (each node's control volume may straddle a partition jump; ``K`` is integrated
  exactly over it).
* The nonlinear system is solved by Newton's method with an analytic Jacobian
  (verified against finite differences in the test suite), Armijo line search,
  a diagonal fallback, and continuation in applied voltage and in the partition
  contrast when a step is difficult.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import solve_banded

from .bernoulli import bernoulli, bernoulli_deriv
from .constants import EPS0, F, R
from .mesh import graded_mesh
from .model import Problem, validate


class SolverError(RuntimeError):
    """Raised when the nonlinear solve cannot reach a consistent state."""


@dataclass
class SolveStats:
    iterations: int = 0
    newton_steps: int = 0
    residual_inf: float = math.inf
    scaled_residual_inf: float = math.inf
    step_inf: float = math.inf
    voltage_stages: int = 1
    partition_stages: int = 1
    converged: bool = False
    wall_spacing: float = 0.0
    uniform_mesh: bool = False
    debye_resolved: bool = True
    lambda_over_L: float = 0.0
    elapsed_s: float = 0.0
    messages: list[str] = field(default_factory=list)


@dataclass
class SolveResult:
    problem: Problem
    x: np.ndarray            # dimensionless node positions [0, 1]
    activity: np.ndarray     # (S, N) dimensionless
    concentration: np.ndarray  # (S, N) mol/m^3
    psi: np.ndarray          # (N,) dimensionless potential, phi / VT
    flux: np.ndarray         # (S,) mol / (m^2 s), +x direction
    flux_faces: np.ndarray   # (S, N-1) mol / (m^2 s)
    charge_density: np.ndarray  # (N,) mol/m^3
    k_cell: np.ndarray       # (S, N)
    stats: SolveStats

    @property
    def current_density(self) -> float:
        return float(F * np.sum(self.flux * np.array([s.charge for s in self.problem.species])))

    @property
    def flux_conservation_error(self) -> float:
        """max relative spread of the steady flux over the film, per species."""
        scale = np.maximum(np.abs(self.flux), 1e-300)
        return float(np.max(np.std(self.flux_faces, axis=1) / scale))

    @property
    def charge_neutrality_error(self) -> float:
        """max |sum z c| normalised by sum |z| c (0 for a perfectly neutral state)."""
        z = np.array([s.charge for s in self.problem.species])
        num = np.abs(np.sum(z[:, None] * self.concentration, axis=0))
        den = np.sum(np.abs(z[:, None]) * self.concentration, axis=0)
        den = np.maximum(den, 1e-300)
        return float(np.max(num / den))


# --------------------------------------------------------------------------- #
# Discretisation helpers
# --------------------------------------------------------------------------- #

def _segments_at(problem: Problem, i: int) -> tuple[np.ndarray, np.ndarray]:
    segs = problem.species[i].segments
    edges = np.array([segs[0].x0] + [s.x1 for s in segs], dtype=float)
    coefs = np.array([s.coefficient for s in segs], dtype=float)
    return edges, coefs


def _segment_index(edges: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Index of the segment containing each query point (right-continuous)."""
    idx = np.searchsorted(edges, xq, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def _build_mesh(problem: Problem, stats: SolveStats):
    """Mesh including every partition breakpoint as a node."""
    N = int(problem.nodes)
    L = problem.thickness
    c_ref = problem.bath_scale
    c_mem = c_ref * max(problem.max_partition, 1e-30)
    eps = problem.relative_permittivity * EPS0
    lam = math.sqrt(eps * problem.thermal_voltage / (F * c_mem))
    x, resolved = graded_mesh(N, lam / L, points_per_debye=problem.points_per_debye)
    stats.lambda_over_L = lam / L

    bps = list(problem.breakpoints)
    if bps:
        x = _insert_points(x, bps, N)
    h = np.diff(x)
    if np.any(h <= 0):
        raise SolverError("mesh construction produced non-positive spacing")
    stats.wall_spacing = float(min(h[0], h[-1]))
    stats.uniform_mesh = bool(np.allclose(h, h[0], rtol=1e-6, atol=0))
    stats.debye_resolved = bool(resolved and stats.wall_spacing <= lam / L)
    if not resolved:
        stats.messages.append(
            "mesh cannot resolve the Debye length at this node count; "
            "result is a coarse-grained solution")
    return x, h, c_ref, lam


def _insert_points(x: np.ndarray, points: list[float], N: int) -> np.ndarray:
    """Return a mesh of N strictly increasing nodes that contains ``points``.

    Points closer than 25% of the local spacing are snapped onto the nearest
    existing node (they are numerically indistinguishable at that resolution).
    """
    x = np.array(x, dtype=float)
    x[0], x[-1] = 0.0, 1.0
    for p in sorted(set(round(float(v), 15) for v in points)):
        if not (0.0 < p < 1.0):
            continue
        h = np.diff(x)
        j = int(np.searchsorted(x, p))
        j = min(max(j, 1), N - 1)
        local = 0.5 * (h[j - 1] + h[min(j, N - 2)])
        if abs(x[j] - p) <= 0.25 * local or abs(x[j - 1] - p) <= 0.25 * local:
            x[min(j, N - 1) if abs(x[j] - p) < abs(x[j - 1] - p) else j - 1] = p
            continue
        # replace the node whose removal least perturbs the local spacing
        # (the one nearest to p), keeping the node count fixed
        cand = j if (x[j] - p) <= (p - x[j - 1]) else j - 1
        if 0 < cand < N - 1:
            x[cand] = p
        else:
            x = np.insert(x, j, p)[:N]
            x[-1] = 1.0
    # repair any accidental duplicates from snapping
    for _ in range(4):
        bad = np.nonzero(np.diff(x) <= 0)[0]
        if bad.size == 0:
            break
        # spread the offending interior nodes uniformly around their neighbours
        for b in bad:
            lo = x[b - 1] if b > 0 else 0.0
            hi = x[b + 1] if b + 1 < N else 1.0
            x[b + 1] = 0.5 * (x[b] + hi) if b + 1 < N else x[b]
            if x[b + 1] <= x[b]:
                x[b] = 0.5 * (lo + x[b + 1])
    if not np.all(np.diff(x) > 0):
        # last resort: synthetic monotone repair
        x = np.maximum.accumulate(x) + np.arange(N) * 1e-15
        x = (x - x[0]) / (x[-1] - x[0])
    return x


def _k_profiles(problem: Problem, x: np.ndarray, h: np.ndarray):
    """Cell-averaged and face partition coefficients for every species."""
    S, N = problem.n_species, len(x)
    xf = 0.5 * (x[:-1] + x[1:])
    k_face = np.empty((S, N - 1))
    k_cell = np.empty((S, N))

    for i in range(S):
        edges, coefs = _segments_at(problem, i)
        k_face[i] = coefs[_segment_index(edges, xf)]
        # exact integral of the piecewise-constant profile over each control
        # volume; centres of the first/last CVs start/end at the wall
        left = np.empty(N)
        right = np.empty(N)
        left[0] = 0.0
        left[1:] = 0.5 * (x[:-1] + x[1:])
        right[:-1] = left[1:]
        right[-1] = 1.0
        width = right - left
        integral = np.zeros(N)
        for lo_edge, hi_edge, k in zip(edges[:-1], edges[1:], coefs):
            seg_lo = np.clip(lo_edge, left, right)
            seg_hi = np.clip(hi_edge, left, right)
            overlap = np.maximum(seg_hi - seg_lo, 0.0)
            integral += k * overlap
        k_cell[i] = integral / width
    return k_face, k_cell


# --------------------------------------------------------------------------- #
# Nonlinear system
# --------------------------------------------------------------------------- #

class _System:
    def __init__(self, problem: Problem, *, k_scale: float = 1.0,
                 k_blend: float | None = None):
        self.problem = problem
        self.stats = SolveStats()
        self.x, self.h, self.c_ref, self.lam = _build_mesh(problem, self.stats)
        self.N = N = len(self.x)
        self.S = S = problem.n_species
        self.M = M = S + 1
        self.W = W = 2 * S + 1
        self.z = np.array([s.charge for s in problem.species], dtype=float)
        self.D = np.array([s.diffusivity for s in problem.species], dtype=float)
        self.VT = problem.thermal_voltage
        self.V = (problem.right.potential - problem.left.potential) / self.VT
        self.uL = np.array(problem.left.concentrations, dtype=float) / self.c_ref
        self.uR = np.array(problem.right.concentrations, dtype=float) / self.c_ref
        # Debye-resolution scale for the Poisson equation
        self.Lam = (F * self.c_ref * problem.thickness**2
                    / (problem.relative_permittivity * EPS0 * self.VT))
        self.Lam_ref = max(self.Lam, 1.0)

        k_face, k_cell = _k_profiles(problem, self.x, self.h)
        if k_blend is not None:
            k_face = (1.0 - k_blend) + k_blend * k_face
            k_cell = (1.0 - k_blend) + k_blend * k_cell
        self.k_face = k_face
        self.k_cell = k_cell
        self.k_face_scaled = k_face * k_scale
        self.k_cell_scaled = k_cell * k_scale

        # geometry caches
        self.inv_h = 1.0 / self.h
        self.hm = 0.5 * (self.h[:-1] + self.h[1:])
        self.z_face = self.z[:, None]  # (S,1)

        # buffers reused across Newton iterations
        self._ab = np.zeros((2 * W + 1, N * M))
        self._dX = np.zeros(N * M)
        self._X = np.zeros(N * M)

    # -- initial guess -----------------------------------------------------
    def initial(self) -> np.ndarray:
        """Electroneutral (Donnan) initial guess.

        Activities are first interpolated between the baths, then a local
        potential is found so that the *local* charge density vanishes with
        every species in Boltzmann equilibrium,
        ``a_i = a_bath(x) exp(-z_i psi)``.  This costs a few Newton iterations
        per node and makes the Poisson residual small on entry even when the
        partition coefficients differ by orders of magnitude, which is what
        makes the stiff Donnan layer tractable.
        """
        N, S, M = self.N, self.S, self.M
        X = np.empty((N, M))
        # Bath activities (w = u_L + (u_R - u_L) x normalized) set the Donnan
        # equilibrium: inside each partition segment the electroneutral
        # activities are a_i = w_i exp(-z_i psi) with sum z_i K_i w_i
        # exp(-z_i psi) = 0.  The wall concentration is K_wall * w, so w is the
        # correct bath reference for the partition coefficient in force.
        uL = self.uL
        uR = self.uR
        w = uL[:, None] + (uR - uL)[:, None] * self.x[None, :]
        X[:, :S] = w.T
        charged = self.z != 0.0
        zc = self.z[charged]
        if zc.size:
            ac = w[charged]
            kc = self.k_cell_scaled[charged]
            zk = zc[:, None] * kc
            psi = np.zeros(N)
            for _ in range(50):
                boltz = np.exp(-zc[:, None] * psi[None, :])
                fv = np.sum(zk * ac * boltz, axis=0)
                dv = np.sum(-(zc**2)[:, None] * kc * ac * boltz, axis=0)
                safe = np.abs(dv) > 1e-300
                step = np.zeros_like(fv)
                step[safe] = -fv[safe] / dv[safe]
                psi = psi + np.clip(step, -1.0, 1.0)
                if np.max(np.abs(fv * np.where(safe, 1.0, 0.0))) < 1e-13:
                    break
            X[:, np.nonzero(charged)[0]] = (
                ac * np.exp(-zc[:, None] * psi[None, :])).T
            X[:, S] = psi
        else:
            X[:, S] = 0.0
        # a uniform field is the right large-scale guess for the potential
        X[:, S] += self.V * self.x - self.V * self.x.mean()
        # enforce the exact Dirichlet data
        X[0, :S] = self.uL
        X[N - 1, :S] = self.uR
        X[0, S] = 0.0
        X[N - 1, S] = self.V
        return X.ravel()

    # -- residual ----------------------------------------------------------
    def residual(self, X: np.ndarray, *, out: np.ndarray | None = None) -> np.ndarray:
        N, S, M = self.N, self.S, self.M
        V = X.reshape(N, M)
        u = V[:, :S].T
        psi = V[:, S]
        R = np.empty((N, M)) if out is None else out.reshape(N, M)
        dpsi = np.diff(psi)
        # steady fluxes (scaled by D cs / L).  B(-d) = d + B(d), so a single
        # Bernoulli evaluation per face suffices.
        for i in range(S):
            d = self.z[i] * dpsi
            bp = bernoulli(d)
            Jf = self.k_face_scaled[i] * (
                bp * (u[i, :-1] - u[i, 1:]) - d * u[i, 1:]) * self.inv_h
            R[1:N - 1, i] = (Jf[1:] - Jf[:-1]) * self.hm / self.D[i]
        # Poisson: (psi_{j+1}-2psi_j+psi_{j-1}) / (h hm) + Lam q = 0, scaled by
        # hm and max(Lam, 1) so both terms stay O(1)
        q = np.einsum("i,ij,ij->j", self.z, self.k_cell_scaled, u)
        grad_diff = ((psi[2:] - psi[1:N - 1]) * self.inv_h[1:]
                     - (psi[1:N - 1] - psi[:-2]) * self.inv_h[:-1])
        R[1:N - 1, S] = ((grad_diff * self.hm) / self.Lam_ref
                         + q[1:N - 1] * self.hm * (self.Lam / self.Lam_ref))
        R[0, :S] = u[:, 0] - self.uL
        R[N - 1, :S] = u[:, N - 1] - self.uR
        R[0, S] = psi[0] - self.V * 0.0
        R[N - 1, S] = psi[N - 1] - self.V
        if out is None:
            return R.ravel()
        out[:] = R.ravel()
        return out

    # -- analytic Jacobian -------------------------------------------------
    def jacobian(self, X: np.ndarray, *, out: np.ndarray | None = None) -> np.ndarray:
        N, S, M, W = self.N, self.S, self.M, self.W
        V = X.reshape(N, M)
        u = V[:, :S].T
        psi = V[:, S]
        ab = self._ab if out is None else out
        ab.fill(0.0)

        def put(row, col, val):
            ab[W + row - col, col] = val

        j = np.arange(1, N - 1)
        dpsi = np.diff(psi)
        for i in range(S):
            d = self.z[i] * dpsi
            dr = d[j]
            dl = d[j - 1]
            bpr, bmr = bernoulli(dr), bernoulli(-dr)
            bpl, bml = bernoulli(dl), bernoulli(-dl)
            dbr, dbl = bernoulli_deriv(dr), bernoulli_deriv(dl)
            hi = self.h[j]
            hl = self.h[j - 1]
            kfr = self.k_face_scaled[i, j]
            kfl = self.k_face_scaled[i, j - 1]
            scale = self.hm / self.D[i]
            r = j * M + i
            # du terms (continuity)
            put(r, j * M + i, scale * (kfr * bpr / hi + kfl * bml / hl))
            put(r, (j + 1) * M + i, scale * (-kfr * bmr / hi))
            put(r, (j - 1) * M + i, scale * (-kfl * bpl / hl))
            # dpsi terms: d(Jf)/dpsi_j and neighbours
            gr = dbr * u[i, j] + bernoulli_deriv(-dr) * u[i, j + 1]
            gl = dbl * u[i, j - 1] + bernoulli_deriv(-dl) * u[i, j]
            z = self.z[i]
            put(r, j * M + S, scale * (-z * (kfr * gr / hi + kfl * gl / hl)))
            put(r, (j + 1) * M + S, scale * (z * kfr * gr / hi))
            put(r, (j - 1) * M + S, scale * (z * kfl * gl / hl))
            # Flux is linear in psi_face, but B(-d) enters with a minus sign, so
            # the face derivative above already carries the right sign; keep the
            # two faces separate to avoid double counting.


        r = j * M + S
        hp, hl = self.h[1:], self.h[:-1]
        qs = self.Lam / self.Lam_ref
        put(r, j * M + S, (-(1.0 / hp + 1.0 / hl)) / self.Lam_ref * self.hm)
        put(r, (j + 1) * M + S, (1.0 / hp) / self.Lam_ref * self.hm)
        put(r, (j - 1) * M + S, (1.0 / hl) / self.Lam_ref * self.hm)
        for i in range(S):
            put(r, j * M + i, qs * self.z[i] * self.k_cell_scaled[i, j] * self.hm)

        for jj in (0, N - 1):
            rr = jj * M + np.arange(M)
            ab[W, rr] = 1.0
        return ab

    # -- Newton ------------------------------------------------------------
    def newton(self, X: np.ndarray, *, maxit: int = 40, tol: float = 1e-13,
               verbose: bool = False,
               max_potential_step: float = 1.0) -> tuple[np.ndarray, dict[str, Any]]:
        """Newton iteration on the row-equilibrated system.

        The continuity and Poisson equations carry wildly different natural
        magnitudes (the Poisson row is scaled by the inverse Debye length), so
        an unweighted residual norm is dominated by whichever block happens to
        be largest.  That makes the Armijo test reject steps that reduce every
        block's *relative* error, and Newton stalls in the Donnan layer.  We
        therefore solve and monitor ``D^-1 J dX = -D^-1 R`` where ``D`` is the
        row-wise maximum absolute Jacobian entry.  The roots are unchanged and
        the scaled residual is an accurate relative-error measure.
        """
        N, S, M, W = self.N, self.S, self.M, self.W
        n = N * M
        X = X.copy()
        nrm = math.inf
        sc_nrm = math.inf
        step = math.inf
        it = 0
        accepted_total = 0
        for it in range(1, maxit + 1):
            R = self.residual(X)
            nrm = float(np.max(np.abs(R)))
            if not np.all(np.isfinite(R)):
                raise SolverError("residual became non-finite")
            ab = self.jacobian(X)
            rs = _row_scale(ab, n, W)
            _scale_rows(ab, rs, n, W)
            Rs = R / rs
            sc_nrm = float(np.max(np.abs(Rs)))
            if verbose:
                print(f"    newton it={it} |R|={nrm:.3e} |R|rel={sc_nrm:.3e}")
            if sc_nrm < tol:
                break
            # solve (D^-1 J) dX = -(D^-1 R) in place
            try:
                dX = solve_banded((W, W), ab, -Rs, overwrite_ab=True,
                                  overwrite_b=True)
            except np.linalg.LinAlgError:
                dX = _regularised_step(ab, -Rs, W)
            if not np.all(np.isfinite(dX)):
                dX = _regularised_step(ab, -Rs, W)
            step = float(np.max(np.abs(dX)))
            if verbose:
                print(f"    newton it={it} |dX|={step:.3e}")
            if step < tol * (1.0 + _state_scale(X, N, S)):
                break
            X, ok, lam = self._line_search(X, dX, rs, sc_nrm,
                                           max_potential_step)
            if not ok:
                # Levenberg–Marquardt style fallback: regularise and retry once
                dX2 = _regularised_step(ab, -Rs, W)
                X, ok, lam = self._line_search(X, dX2, rs, sc_nrm,
                                               max_potential_step)
                if not ok:
                    if step < 1e-9 * (1.0 + _state_scale(X, N, S)):
                        break
                    return X, {"converged": False, "iterations": it,
                               "residual": nrm, "scaled_residual": sc_nrm,
                               "step": step, "reason": "line search failed"}
            accepted_total += 1
            if step < tol * (1.0 + _state_scale(X, N, S)):
                break
        R = self.residual(X)
        nrm = float(np.max(np.abs(R)))
        scaled_step = step / (1.0 + _state_scale(X, N, S))
        converged = bool(scaled_step < tol * 10 or sc_nrm < tol)
        return X, {"converged": converged, "iterations": it,
                   "residual": nrm, "scaled_residual": sc_nrm,
                   "step": scaled_step, "accepted_steps": accepted_total}

    def _line_search(self, X, dX, rs, nrm, max_potential_step=1.0):
        N, S, M = self.N, self.S, self.M
        lam = 1.0
        # trust region in activity and potential units
        scal = np.empty_like(dX)
        V = X.reshape(N, M)
        scal.reshape(N, M)[:, :S] = np.maximum(V[:, :S], 0.05)
        pscale = max(1.0, np.max(np.abs(V[:, S])))
        scal.reshape(N, M)[:, S] = pscale
        big = np.max(np.abs(dX) / scal)
        if big > 2.0:
            lam = 2.0 / big
        # cap the potential update, which is what destabilises the Donnan layer
        pd = np.max(np.abs(dX.reshape(N, M)[:, S]))
        if pd * lam > max_potential_step:
            lam = max_potential_step / pd
        for _ in range(40):
            Xn = X + lam * dX
            Vn = Xn.reshape(N, M)
            if np.min(Vn[:, :S]) > -1e-12:
                rn = np.max(np.abs(self.residual(Xn) / rs))
                if np.isfinite(rn) and rn < nrm * (1.0 - 1e-4 * lam):
                    return Xn, True, lam
            lam *= 0.5
        return X, False, lam


def _state_scale(X, N, S):
    M = S + 1
    V = X.reshape(N, M)
    return float(max(np.max(np.abs(V[:, :S]), initial=0.0),
                     np.max(np.abs(V[:, S]), initial=0.0)))


def _row_scale(ab, n, W):
    """Row-wise max |entry| of a banded matrix in ``solve_banded`` storage."""
    rs = np.zeros(n)
    for k in range(-W, W + 1):
        vals = np.abs(ab[W + k])
        if k >= 0:
            if k < n:
                np.maximum(rs[k:], vals[:n - k], out=rs[k:])
        else:
            np.maximum(rs[:n + k], vals[-k:], out=rs[:n + k])
    rs[rs == 0.0] = 1.0
    return rs


def _scale_rows(ab, rs, n, W):
    """Divide every row of a banded matrix by ``rs`` in place."""
    for k in range(-W, W + 1):
        if k >= 0:
            if k < n:
                ab[W + k, :n - k] /= rs[k:]
        else:
            ab[W + k, -k:] /= rs[:n + k]


def _regularised_step(ab, rhs, W, tau=1e-10):
    """Solve (A + tau I) x = rhs when the bare banded solve is singular."""
    a = ab.copy()
    n = a.shape[1]
    diag = a[W].copy()
    mag = np.mean(np.abs(diag)) or 1.0
    a[W] = diag + tau * mag
    return solve_banded((W, W), a, rhs)


# --------------------------------------------------------------------------- #
# Public solve entry point
# --------------------------------------------------------------------------- #

def _assemble_result(problem, sysm, X, stats) -> SolveResult:
    N, S, M = sysm.N, sysm.S, sysm.M
    V = X.reshape(N, M)
    u = V[:, :S].T
    psi = V[:, S]
    dpsi = np.diff(psi)
    flux_faces = np.empty((S, N - 1))
    for i in range(S):
        d = sysm.z[i] * dpsi
        bp = bernoulli(d)
        Jf = sysm.k_face[i] * (bp * (u[i, :-1] - u[i, 1:])
                               - d * u[i, 1:]) * sysm.inv_h
        flux_faces[i] = Jf * sysm.D[i] * sysm.c_ref / problem.thickness
    flux = flux_faces.mean(axis=1)
    concentration = sysm.k_cell * sysm.c_ref * u
    q = np.sum(sysm.z[:, None] * concentration, axis=0)
    return SolveResult(
        problem=problem,
        x=sysm.x,
        activity=u,
        concentration=concentration,
        psi=psi,
        flux=flux,
        flux_faces=flux_faces,
        charge_density=q,
        k_cell=sysm.k_cell,
        stats=stats,
    )


def solve(problem: Problem, *, warm_start: SolveResult | None = None,
          verbose: bool = False) -> SolveResult:
    """Solve the steady PNP system for ``problem``.

    Continuation is used automatically: the applied voltage is ramped from 0 in
    stages no larger than a few thermal voltages, and if a stage fails the
    partition contrast is ramped from the neutral membrane as a fallback.  A
    ``warm_start`` result (same geometry and species) seeds the activity and
    potential profiles.
    """
    import time
    validate(problem)
    t0 = time.perf_counter()
    sysm = _System(problem)
    stats = sysm.stats
    S = problem.n_species
    V_target = sysm.V

    info = {"converged": True, "iterations": 0}
    total_its = 0
    partition_stage = 1
    ramp = sysm.x  # psi is linear in x for a uniform field

    # Start from a V=0 equilibrium, then ramp the potential profile and the
    # right-hand Dirichlet value together.  Building the initial guess at the
    # full target voltage and then clamping it to a small stage would leave the
    # interior potential at the target while the boundary sits at the stage
    # value, a mismatch of several thermal voltages that Newton has to remove.
    prev_v = 0.0
    if warm_start is not None and _compatible(problem, warm_start.problem):
        X = np.empty((sysm.N, sysm.M))
        aw = _resample(warm_start.x, warm_start.activity, sysm.x)
        pw = _resample(warm_start.x, warm_start.psi[None, :], sysm.x)[0]
        X[:, :S] = np.clip(aw, 0.0, None).T
        X[:, S] = pw
        X = X.ravel()
        # the warm start is a solution at its own applied voltage; ramp from it
        prev_v = float(pw[-1] - pw[0])
        sysm.V = prev_v
    else:
        sysm.V = 0.0  # initial() must not pre-impose the target field
        X = sysm.initial()

    n_stage = max(1, int(math.ceil(abs(V_target - prev_v) / 4.0)))
    n_stage = min(n_stage, 60)
    if V_target != prev_v:
        stages = np.linspace(prev_v, V_target, n_stage + 1)[1:]
    else:
        # still run one Newton pass so the returned state is certified even
        # when the initial guess already satisfies the boundary data
        stages = np.array([V_target])

    # voltage continuation
    for k, tv in enumerate(stages):
        sysm.V = tv
        Vm = X.reshape(sysm.N, sysm.M)
        Vm[:, S] += (tv - prev_v) * ramp
        Vm[-1, S] = tv
        prev_v = tv
        X, info = sysm.newton(X, verbose=verbose)
        total_its += info["iterations"]
        stats.voltage_stages = k + 1
        if not info["converged"]:
            break

    if not info["converged"]:
        # partition-contrast homotopy: K = (1-t) + t K
        best = None
        for t in (0.25, 0.5, 0.75, 1.0):
            alt = _System(problem, k_blend=t)
            alt.V = V_target
            Xa = alt.initial()
            Xa, ia = alt.newton(Xa, verbose=verbose)
            if ia["converged"]:
                X, sysm = Xa, alt
                info = ia
                best = t
                partition_stage = int(t * 4)
                break
        stats.partition_stages = partition_stage
        if best is None:
            # restore the real system for reporting
            sysm = _System(problem)
            stats.messages.append("nonlinear solve did not converge")

    stats.iterations = total_its + info["iterations"]
    stats.newton_steps = stats.iterations
    stats.residual_inf = float(info.get("residual", math.inf))
    stats.scaled_residual_inf = float(info.get("scaled_residual", math.inf))
    stats.step_inf = float(info.get("step", math.inf))
    stats.converged = bool(info["converged"])
    stats.elapsed_s = time.perf_counter() - t0
    stats.voltage_stages = max(stats.voltage_stages, 1)
    if V_target == 0:
        stats.voltage_stages = 1

    result = _assemble_result(problem, sysm, X, stats)
    if not stats.converged:
        raise SolverError(
            f"PNP solve did not converge (residual {stats.residual_inf:.2e}, "
            f"step {stats.step_inf:.2e})")
    # sanity: non-negative activities and a finite flux
    if np.any(result.activity < -1e-8) or not np.all(np.isfinite(result.flux)):
        raise SolverError("solver produced a non-physical state")
    try:
        result.flux_faces.setflags(write=False)
    except Exception:
        pass
    return result


def _target_of(X: np.ndarray, sysm: _System) -> float:
    return float(X.reshape(sysm.N, sysm.M)[-1, sysm.S])


def _compatible(p: Problem, other: Problem) -> bool:
    if p.thickness != other.thickness or p.n_species != other.n_species:
        return False
    return all(a.charge == b.charge for a, b in zip(p.species, other.species))


def _resample(x_old: np.ndarray, values: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Linear interpolation of profiles onto a new mesh (clamped at walls)."""
    if values.ndim == 1:
        return np.interp(x_new, x_old, values)
    out = np.empty((values.shape[0], len(x_new)))
    for i in range(values.shape[0]):
        out[i] = np.interp(x_new, x_old, values[i])
    return out
