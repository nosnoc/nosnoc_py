"""
Two discs that must swap positions while avoiding a central obstacle, solved as an optimal control
problem with the FESD-J discretization of a Complementarity Lagrangian System (CLS).

Only the first disc is actuated (a thrust force ``u``). The second disc can only be moved by making
inelastic contact with the first one. The optimizer discovers a trajectory in which the first disc
pushes the second around the obstacle so that both reach the other's initial position.
"""
from pathlib import Path

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import nosnoc

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
DEFAULT_SOLUTION_PATH = RESULTS_DIR / "ocp_solution.npz"

# ------------------------------------------------------------------ problem data

# masses and radii of the two discs
M1, M2 = 2.0, 1.0
R1, R2 = 0.3, 0.2

# obstacle (a disc the two bodies must go around)
R_OB = 1.0
Q_OB = np.array([0.0, 0.0])

# initial and (swapped) target positions of the disc centers
Q10 = np.array([-2.0, 0.0])
Q20 = np.array([2.0, 0.0])
X0 = np.concatenate([Q10, Q20, np.zeros(4)])
X_REF = np.concatenate([Q20, Q10, np.zeros(4)])  # swap the two discs, at rest

# drag force parameters (regularized so the norm is smooth at zero velocity)
CV = 2.0
DRAG_EPS = 1e-1

# horizon and discretization
T = 4.0
N_STAGES = 50
N_FE = 2
N_S = 2

# bounds
UBX = np.array([10.0, 10.0, 10.0, 10.0, 5.0, 5.0, 5.0, 5.0])
UBU = np.array([30.0, 30.0])

# objective weights
Q_DIAG = np.array([10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0])
R_DIAG = np.array([0.1, 0.1])
Q_TERMINAL_SCALE = 100.0


def get_disc_model():
    """Build the two-disc manipulation problem as a `nosnoc.model.Cls`."""
    q = ca.SX.sym("q", 4)
    v = ca.SX.sym("v", 4)
    u = ca.SX.sym("u", 2)
    x = ca.vertcat(q, v)

    q1, q2 = q[0:2], q[2:4]
    v1, v2 = v[0:2], v[2:4]

    # A velocity dependent drag acting on both discs, regularized at zero velocity.
    f_drag = CV*ca.vertcat(v1/ca.norm_2(v1 + DRAG_EPS), v2/ca.norm_2(v2 + DRAG_EPS))
    # Only the first disc is actuated.
    f_v = ca.vertcat(u, 0.0, 0.0) - f_drag

    # Single contact between the two discs: they may not interpenetrate.
    f_c = ca.norm_2(q1 - q2)**2 - (R1 + R2)**2

    # Obstacle avoidance as a path constraint g_path <= 0: each disc center must stay outside a
    # circle of radius (r_ob + r_i) around the obstacle.
    g_path = -ca.vertcat(
        ca.sumsqr(q1 - Q_OB) - (R_OB + R1)**2,
        ca.sumsqr(q2 - Q_OB) - (R_OB + R2)**2,
    )

    x_ref = ca.DM(X_REF)
    Q = ca.diag(ca.DM(Q_DIAG))
    R = ca.diag(ca.DM(R_DIAG))
    f_q = (x - x_ref).T@Q@(x - x_ref) + u.T@R@u
    f_q_T = Q_TERMINAL_SCALE*(x - x_ref).T@Q@(x - x_ref)

    return nosnoc.model.Cls(
        x=x,
        u=u,
        x0=X0,
        M=np.diag([M1, M1, M2, M2]),
        f_v=f_v,
        f_c=f_c,
        e=0.0,          # inelastic impacts
        mu=0.0,         # frictionless
        lbx=-UBX, ubx=UBX,
        lbu=-UBU, ubu=UBU,
        # g_path <= 0. The upper bound must be given explicitly, the model default is +inf.
        g_path=g_path, lbg_path=-np.inf*np.ones(2), ubg_path=np.zeros(2),
        f_q=f_q,
        f_q_T=f_q_T,
        name="disc_around_obstacle",
    )


def get_default_options(**kwargs):
    default_args = {
        "N_stages": N_STAGES,
        "N_finite_elements": N_FE,
        "n_s": N_S,
        "rk_scheme": nosnoc.RKScheme.RADAU_IIA,

        "use_fesd": False,
        #NOTE: this can be changed to nosnoc.ClsDiscretization.RELAXED_OC
        "cls_discretization": nosnoc.ClsDiscretization.FESD_J, 

        # For Patel OC use FE_FE, use FE_FE as default
        "cross_comp_mode": nosnoc.CrossComplementarityMode.FE_FE,
        "step_equilibration": nosnoc.StepEquilibrationMode.L2_RELAXED_SCALED,
       
                 
        "g_path_at_fe": True,    # enforce the obstacle constraint at every finite element boundary
        "T": T,
        # NOTE: these are options for PATEL OC, for 20 percent box constraints on the step size
        #"rho_h": 0.0, # no step equilibration, h stay free in [(1-gamma_h)h0, (1+gamma_h)h0]
        #"gamma_h": 0.2, # step size bounds for step equilibration

    }
    return nosnoc.Options(**(default_args | kwargs))


def get_default_solver_options(**kwargs):
    solver_opts = nosnoc.mpccsol.plugins.reg_homotopy.RegHomotopyOptions()
    solver_opts.homotopy_update_slope = 0.1
    solver_opts.sigma_0 = 1e1
    solver_opts.complementarity_tol = 1e-6
    solver_opts.N_homotopy = 100
    solver_opts.opts_casadi_nlp["ipopt"]["max_iter"] = 2000
    for k, val in kwargs.items():
        setattr(solver_opts, k, val)
    return solver_opts


def solve(opts=None, solver_opts=None):
    model = get_disc_model()
    if opts is None:
        opts = get_default_options()
    if solver_opts is None:
        solver_opts = get_default_solver_options()
    solver = nosnoc.OcpSolver(model, opts, solver_opts)
    stats = solver.solve()
    return solver, stats


def save_solution(solver, stats=None, path=None):
    """
    Save the OCP solution to an ``.npz`` file for later reload.

    Arrays (load with ``load_solution``):
      x, u              -- ``solver.get("x")``, ``solver.get("u")``
      t, t_u            -- state and control time grids
      x_full            -- all collocation states (``get_full("x")``)
      lambda_normal     -- contact forces at RK stages (``get_full``)
      Lambda_normal     -- impact impulses (``get_full``), if present
      y_gap             -- gap lift variables (``get_full``)
      objective         -- scalar cost
      converged         -- 1 if solver reported convergence, else 0
      T, N_stages, N_FE, n_s -- discretization metadata
      X0, X_REF         -- initial / reference state used in this run
    """
    path = Path(path) if path is not None else DEFAULT_SOLUTION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "x": np.asarray(solver.get("x"), dtype=float),
        "u": np.asarray(solver.get("u"), dtype=float),
        "t": np.asarray(solver.get_time_grid(), dtype=float),
        "t_u": np.asarray(solver.get_control_grid(), dtype=float),
        "x_full": np.asarray(solver.get_full("x"), dtype=float),
        "objective": float(np.asarray(solver.get_objective()).item()),
        "T": float(T),
        "N_stages": int(N_STAGES),
        "N_FE": int(N_FE),
        "n_s": int(N_S),
        "X0": np.asarray(X0, dtype=float),
        "X_REF": np.asarray(X_REF, dtype=float),
        "R1": float(R1),
        "R2": float(R2),
        "R_OB": float(R_OB),
        "Q_OB": np.asarray(Q_OB, dtype=float),
    }

    for field in ("lambda_normal", "Lambda_normal", "y_gap", "h"):
        try:
            val = solver.get_full(field)
        except Exception:
            val = None
        if val is not None:
            payload[field] = np.asarray(val, dtype=float)

    if stats is not None:
        payload["converged"] = int(bool(stats.get("converged", False)))
        if "wall_time_total" in stats:
            payload["wall_time_total"] = float(stats["wall_time_total"])
    else:
        payload["converged"] = -1  # unknown

    np.savez_compressed(path, **payload)
    print(f"Saved OCP solution to {path}")
    return path


def load_solution(path=None):
    """
    Load a previously saved OCP solution.

    Returns an ``np.lib.npyio.NpzFile`` (dict-like). Use ``with load_solution() as sol:``
    or call ``sol.close()`` when finished. Example::

        sol = load_solution()
        x, u, t = sol["x"], sol["u"], sol["t"]
        print(sol["objective"], bool(sol["converged"]))
        sol.close()
    """
    path = Path(path) if path is not None else DEFAULT_SOLUTION_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved solution at {path}. Run the example once to create it."
        )
    return np.load(path)


def _circle(radius, center):
    tt = np.linspace(0, 2*np.pi, 100)
    return radius*np.cos(tt) + center[0], radius*np.sin(tt) + center[1]


def animate(x, save_path=None, show=True, r1=None, r2=None, r_ob=None, q_ob=None,
            x_ref=None, T_horizon=None, n_stages=None, n_fe=None):
    """
    Animate the two discs. ``x`` is the CLS state trajectory from ``solver.get("x")``
    or from a saved solution ``sol["x"]``.
    """
    nosnoc.latexify_plot()
    r1 = R1 if r1 is None else float(r1)
    r2 = R2 if r2 is None else float(r2)
    r_ob = R_OB if r_ob is None else float(r_ob)
    q_ob = Q_OB if q_ob is None else np.asarray(q_ob, dtype=float)
    x_ref = X_REF if x_ref is None else np.asarray(x_ref, dtype=float)
    T_horizon = T if T_horizon is None else float(T_horizon)
    n_stages = N_STAGES if n_stages is None else int(n_stages)
    n_fe = N_FE if n_fe is None else int(n_fe)

    # For a CLS `get` reports both boundary states of every finite element, so that the velocity
    # jumps are visible in `plot_time_series`. The positions are continuous, therefore every second
    # row is a duplicate here and only the finite element end points are animated.
    x = np.asarray(x, dtype=float)[::2]
    q1, q2 = x[:, 0:2], x[:, 2:4]
    n_frames = q1.shape[0]

    lim = np.max(np.abs(x[:, 0:4])) + 1.0

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel("$y$ [m]")
    ax.grid()

    ax.plot(*_circle(r_ob, q_ob), "k-", lw=1.5)
    ax.plot(*_circle(r1, x_ref[0:2]), color="C0", alpha=0.4)
    ax.plot(*_circle(r2, x_ref[2:4]), color="C3", alpha=0.4)

    (disc1,) = ax.plot([], [], "-", color="C0", lw=2, label="disc 1")
    (disc2,) = ax.plot([], [], "-", color="C3", lw=2, label="disc 2")
    (trail1,) = ax.plot([], [], "-", color="C0", alpha=0.3)
    (trail2,) = ax.plot([], [], "-", color="C3", alpha=0.3)
    ax.legend(loc="upper right")

    def update(frame):
        disc1.set_data(*_circle(r1, q1[frame]))
        disc2.set_data(*_circle(r2, q2[frame]))
        trail1.set_data(q1[:frame+1, 0], q1[:frame+1, 1])
        trail2.set_data(q2[:frame+1, 0], q2[:frame+1, 1])
        return disc1, disc2, trail1, trail2

    h0 = T_horizon / (n_stages * n_fe)
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000*h0, blit=False)

    if save_path is not None:
        anim.save(save_path, writer=PillowWriter(fps=max(1, int(1/h0))))
        print(f"  saved animation to {save_path}")
    if show:
        plt.show()
    return anim


def plot_time_series(x, u, t, t_u):
    """Velocities of both discs and the optimal control over time."""
    nosnoc.latexify_plot()
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    t = np.asarray(t, dtype=float)
    t_u = np.asarray(t_u, dtype=float)

    fig, axs = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axs[0].plot(t, x[:, 4], label="$v_{1,x}$")
    axs[0].plot(t, x[:, 5], label="$v_{1,y}$")
    axs[0].set_ylabel("$v_1$")
    axs[0].legend(); axs[0].grid()
    axs[1].plot(t, x[:, 6], label="$v_{2,x}$")
    axs[1].plot(t, x[:, 7], label="$v_{2,y}$")
    axs[1].set_ylabel("$v_2$")
    axs[1].legend(); axs[1].grid()
    axs[2].step(t_u, np.vstack([u, u[-1]]), where="post")
    axs[2].set_ylabel("$u$")
    axs[2].set_xlabel("$t$ [s]")
    axs[2].legend(["$u_1$", "$u_2$"]); axs[2].grid()
    plt.tight_layout()
    plt.show()


def example(do_plot=True, save_gif=False, solution_path=None):
    solver, stats = solve()
    sol_path = save_solution(solver, stats, path=solution_path)

    x = solver.get("x")
    u = solver.get("u")
    t = solver.get_time_grid()
    t_u = solver.get_control_grid()
    q_end = x[-1, 0:4]
    print("disc around obstacle (CLS OCP)")
    print(f"  converged: {stats.get('converged', '?')}")
    print(f"  terminal position error {np.linalg.norm(q_end - X_REF[0:4]):.3e}")
    print(f"  solution file: {sol_path}")
    if do_plot:
        gif_path = None
        if save_gif:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            gif_path = str(RESULTS_DIR / "discs_switch_position_obstacle.gif")
        animate(x, save_path=gif_path)
        plot_time_series(x, u, t, t_u)
    return solver, stats, sol_path


if __name__ == "__main__":
    example()
