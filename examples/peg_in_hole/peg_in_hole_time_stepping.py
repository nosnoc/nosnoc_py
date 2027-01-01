from itertools import combinations

import numpy as np

from peg_in_hole_2d_cls import T, N_STAGES, PREPRINT_TAU_1, PEG, ENVIRONMENT
from nosnoc.model.growth_distance import _barrier_central_path

TAU_FINAL = PREPRINT_TAU_1*0.5**4
M_INV = np.diag(1/np.array([1.0, 1.0, (1.0**2 + 2.0**2)/12]))
C = np.array([0.0, 0.0, 2.0])
DR = np.array([[0.0, -1.0], [1.0, 0.0]])


class SmoothedGap:
    """Central path growth distance (lambda*y = tau) of the peg to one obstacle, warm started along the motion."""
    def __init__(self, P_env, rho_env, tau):
        self.tau = tau
        self.n_i = PEG.n_h
        self.A = np.vstack([np.zeros((PEG.n_h, 3)), np.c_[P_env.G, np.zeros(P_env.n_h)]])
        self.A[:, 2] = -1.0
        self.b = np.r_[np.zeros(PEG.n_h), P_env.h + P_env.G@rho_env]
        self.z = None

    def _set_pose(self, q):
        c, s = np.cos(q[2]), np.sin(q[2])
        R = np.array([[c, -s], [s, c]])
        GR = PEG.G@R.T
        self.A[:self.n_i, :2] = GR
        self.b[:self.n_i] = PEG.h + GR@q[:2]
        return GR, PEG.G@(DR@R).T

    def _cold_start(self):
        self.z = _barrier_central_path(self.A, self.b, C, self.tau)
        self.lam = self.tau/(self.b - self.A@self.z)

    def __call__(self, q):
        """Gap, its exact gradient and the contact force direction of the model."""
        GR, dGR = self._set_pose(q)
        A, b, tau = self.A, self.b, self.tau
        if self.z is None:
            self._cold_start()
        z, lam = self.z.copy(), self.lam.copy()
        z[2] += max(0.0, np.max(A@z - b) + 0.1*tau)
        for _ in range(60):
            y = b - A@z
            r_dual = C + A.T@lam
            r_comp = lam*y - tau
            if max(np.abs(r_dual).max(), np.abs(r_comp).max()/tau) < 1e-10:
                break
            H = A.T@((lam/y)[:, None]*A)
            dz = np.linalg.solve(H, -r_dual + A.T@(r_comp/y))
            dlam = (-r_comp + lam*(A@dz))/y
            dy = -A@dz
            step = 1.0
            for v, dv in ((y, dy), (lam, dlam)):
                neg = dv < 0
                if neg.any():
                    step = min(step, 0.995*np.min(-v[neg]/dv[neg]))
            z, lam = z + step*dz, lam + step*dlam
        else:
            self._cold_start()
            z, lam = self.z, self.lam
        self.z, self.lam = z, lam
        y = b - A@z

        n_i = self.n_i
        dy_dq = np.zeros((len(b), 3))
        dy_dq[:n_i, :2] = GR
        dy_dq[:n_i, 2] = dGR@(q[:2] - z[:2])
        force = -dy_dq.T@lam
        w = lam/y
        rhs = np.zeros((3, 3))
        rhs[:] = A.T@(w[:, None]*dy_dq)
        rhs[:2, 2] -= dGR.T@lam[:n_i]
        dz_dq = np.linalg.solve(A.T@(w[:, None]*A), rhs)
        return 2*z[2], 2*dz_dq[2], force


def _contact_impulse(W, s):
    """Solve 0 <= p, W p + s >= 0, p*(W p + s) = 0 by enumeration of the active sets."""
    n = len(s)
    if np.all(s >= 0):
        return np.zeros(n)
    best, best_res = np.zeros(n), np.inf
    for size in range(1, n + 1):
        for active in combinations(range(n), size):
            idx = list(active)
            p = np.zeros(n)
            p[idx] = np.linalg.lstsq(W[np.ix_(idx, idx)], -s[idx], rcond=1e-10)[0]
            res = max(np.max(-p), np.max(-(W@p + s)))
            if res < 1e-12:
                return p
            if res < best_res:
                best, best_res = p, res
    return best


def simulate(x0, u, is_cls, steps, tau=TAU_FINAL, environment=ENVIRONMENT, t_end=T):
    """Velocity level time stepping with plastic impacts, returns the states at the control stage boundaries."""
    gaps = [SmoothedGap(P, rho, tau) for P, rho in environment]
    h = t_end/N_STAGES/steps
    q = np.array(x0[:3], dtype=float)
    v = np.array(x0[3:6], dtype=float) if is_cls else np.zeros(3)
    M_inv = M_INV if is_cls else np.eye(3)
    states, min_gap = [np.r_[q, v]], np.inf
    for u_k in u:
        for _ in range(steps):
            v_free = v + h*M_INV@u_k if is_cls else u_k
            phi, G, F = (np.array(m) for m in zip(*(gap(q) for gap in gaps)))
            min_gap = min(min_gap, phi.min())
            p = _contact_impulse(G@M_inv@F.T, G@v_free + phi/h)
            v = v_free + M_inv@F.T@p
            q = q + h*v
        states.append(np.r_[q, v])
    return np.array(states), min_gap
