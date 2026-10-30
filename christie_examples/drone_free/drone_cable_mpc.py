"""
Closed-loop MPC for the planar tethered-drone (`drone_free`) example.

This file is **standalone**: it does not modify `drone_cable_model.py`,
`drone_cable_ocp.py`, or the other existing scripts. It only *imports*
physical defaults / the kinematic arc reference builder from those modules.

Architecture (mirrors ``examples/cart_pole_with_friction/main_cart_pole_mpc.py``):

  1. **Prediction model**  -- CLS with running + terminal tracking cost,
     used inside ``nosnoc.rtopt.FullMPC`` (full nonlinear MPCC each step).
  2. **Plant model**       -- same dynamics / contacts, no cost, integrated
     with a finer FESD grid under the applied control.
  3. **Closed-loop loop**  -- for k = 0..N_mpc-1:
        set sliding reference window -> mpc.update(x) -> apply u for one
        sampling interval on the plant -> mpc.prepare(shift warm-start).

Run::

    conda activate pin312   # or whatever env has nosnoc
    python drone_cable_mpc.py

Design notes and alternatives are in the module-level comments below and in
the printed summary when you run the script.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

local_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(local_path)
results_path = os.path.join(local_path, "results_mpc")
os.makedirs(results_path, exist_ok=True)

import nosnoc

from drone_cable_model import (
    DroneCableConfig,
    DroneCableOCPConfig,
    build_reference_trajectory,
)
import drone_cable_plot as plots

# =============================================================================
# MPC configuration
# =============================================================================
@dataclass
class DroneCableMPCConfig:
    """
        Closed-loop MPC settings.

        Why these defaults (vs the open-loop OCP in ``DroneCableOCPConfig``):
        - ``sampling_time`` matches the open-loop OCP
        - ``Q_terminal`` is *stronger* than the open-loop (1,1,1). In receding
            horizon, a weak terminal cost makes the controller myopic.
        - ``cross_comp_mode=FE_FE`` (set in options below) is cheaper than
            ``FE_STAGE``; cart-pole MPC uses FE_FE for the same reason.
    """

    cfg = DroneCableConfig()
    # Prediction horizon (one OCP solve per feedback step)
    sampling_time: float = 0.11
    N_horizon: int = 17

    # Closed-loop length (number of times we call mpc.update)
    N_mpc: int = 70

    # Discretization inside each prediction / plant step
    n_s: int = 2
    N_finite_elements: int = 2   # prediction OCP
    N_FE_sim: int = 2            # plant integrator (finer under the same u)

    # Homotopy (keep modest; warm-start carries most of the load after step 0)
    homotopy_update_slope: float = 0.2
    N_homotopy: int = 12
    complementarity_tol: float = 1e-6
    print_level: int = 2         # inside the MPC loop

    max_thrust: float = 15.0
    restitution: float = 0.0

    # Tracking weights (position / pitch). Stronger terminal than open-loop.
    Q: np.ndarray = field(default_factory=lambda: np.diag([100.0, 100.0, 1.0]))
    Q_terminal: np.ndarray = field(default_factory=lambda: np.diag([100.0, 100.0, 10.0]))
    R: np.ndarray = field(default_factory=lambda: np.diag([0.01, 0.01]))

    # Mission endpoints (same arc as open-loop drone_free)
    x_init: np.ndarray = field(default_factory=lambda: np.array([2.0, 0.0, 0.0]))
    x_final: np.ndarray = field(default_factory=lambda: np.array([-2.0, 0.0, 0.0]))
    v_init: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    u_init = 0.5 * cfg.mass * cfg.gravity * np.ones(cfg.nu)
    arc_height: float = 4.0

# =============================================================================
# Models (local copies -- MPC needs parametric terminal ref)
# =============================================================================
def drone_mpc_model(cfg: DroneCableConfig, mpc_cfg: DroneCableMPCConfig):
    """
        Prediction model for FullMPC.

        Differences vs ``build_drone_cable_model`` in drone_cable_model.py:
        - Terminal reference is a **p_global** parameter (updated every MPC step
        to the end of the sliding window), not a numeric constant baked in at
        build time.
        - Stage reference remains **p_time_var** (one value per control interval).
    """
    nx, nu = cfg.nx, cfg.nu

    q = ca.SX.sym("q", nx)
    v = ca.SX.sym("v", nx)
    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)

    pitch = q[2]
    f_left, f_right = u[0], u[1]

    # ------------------------------------------------------------------ rigid body dynamics
    M = np.diag([cfg.mass, cfg.mass, cfg.inertia])

    Fx_thrust = -(f_left + f_right) * ca.sin(pitch)
    Fz_thrust = (f_left + f_right) * ca.cos(pitch)
    torque_thrust = (f_right - f_left) * cfg.d

    # Generalized force excluding contact forces
    f_v = ca.vertcat(
        Fx_thrust,
        Fz_thrust - cfg.mass * cfg.gravity,
        torque_thrust,
    )
    
    # ------------------------------------------------------------------ contact gap functions
    f_c_ground = q[1]
    diff = q[0:2] - ca.DM(cfg.cable_origin)
    dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)
    f_c_cable = cfg.cable_length - dist
    f_c = ca.vertcat(f_c_ground, f_c_cable)

    # ------------------------------------------------------------------ reference-tracking cost
    x_ref_stage = ca.SX.sym("x_ref_stage", nx)   # p_time_var
    x_ref_term = ca.SX.sym("x_ref_term", nx)     # p_global

    u_hover = 0.5 * cfg.mass * cfg.gravity * ca.DM.ones(nu)
    f_q = (q - x_ref_stage).T @ mpc_cfg.Q @ (q - x_ref_stage) \
        + (u - u_hover).T @ mpc_cfg.R @ (u - u_hover)
    f_q_T = (q - x_ref_term).T @ mpc_cfg.Q_terminal @ (q - x_ref_term)

    # ------------------------------------------------------------------ bounds / initial state
    lbu = np.full(nu, -mpc_cfg.max_thrust)
    ubu = np.full(nu, mpc_cfg.max_thrust)
    x0 = np.concatenate([mpc_cfg.x_init, mpc_cfg.v_init])

    return nosnoc.model.Cls(
        x=x,
        u=u, lbu=lbu, ubu=ubu, u0=mpc_cfg.u_init,
        x0=x0,
        M=M,
        f_v=f_v,
        f_c=f_c,
        e=mpc_cfg.restitution,
        mu=0.0,
        p_global=x_ref_term, p_global_val=np.zeros(nx),
        p_time_var=x_ref_stage, p_time_var_val=np.zeros(nx),
        f_q=f_q,
        f_q_T=f_q_T,
        name="drone_free_mpc_prediction",
    )

def build_mpc_plant_model(cfg: DroneCableConfig, mpc_cfg: DroneCableMPCConfig):
    """Plant model: same CLS physics, no cost (integrator only)."""
    nx, nu = cfg.nx, cfg.nu

    q = ca.SX.sym("q", nx)
    v = ca.SX.sym("v", nx)
    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)

    pitch = q[2]
    f_left, f_right = u[0], u[1]

    M = np.diag([cfg.mass, cfg.mass, cfg.inertia])
    Fx_thrust = -(f_left + f_right) * ca.sin(pitch)
    Fz_thrust = (f_left + f_right) * ca.cos(pitch)
    torque_thrust = (f_right - f_left) * cfg.d
    f_v = ca.vertcat(Fx_thrust, Fz_thrust - cfg.mass * cfg.gravity, torque_thrust)

    f_c_ground = q[1]
    diff = q[0:2] - ca.DM(cfg.cable_origin)
    dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)
    f_c_cable = cfg.cable_length - dist
    f_c = ca.vertcat(f_c_ground, f_c_cable)

    lbu = np.full(nu, -mpc_cfg.max_thrust)
    ubu = np.full(nu, mpc_cfg.max_thrust)
    x0 = np.concatenate([mpc_cfg.x_init, mpc_cfg.v_init])

    return nosnoc.model.Cls(
        x=x,
        u=u, lbu=lbu, ubu=ubu, u0=mpc_cfg.u_init,
        x0=x0,
        M=M,
        f_v=f_v,
        f_c=f_c,
        e=mpc_cfg.restitution,
        mu=0.0,
        name="drone_free_mpc_plant",
    )

# =============================================================================
# nosnoc Options builders
# =============================================================================
def get_nosnoc_options(mpc_cfg: DroneCableMPCConfig) -> nosnoc.Options:
    """
    Discretization of the *prediction* OCP inside FullMPC.

    Choices:
      - cross_comp_mode=FE_FE: fewer complementarities than FE_STAGE (faster
        MPC). Swap to FE_STAGE if contact accuracy looks poor.
    """
    return nosnoc.Options(
        T=mpc_cfg.N_horizon * mpc_cfg.sampling_time,
        N_stages=mpc_cfg.N_horizon,
        N_finite_elements=mpc_cfg.N_finite_elements,
        n_s=mpc_cfg.n_s,
        rk_scheme=nosnoc.RKScheme.RADAU_IIA,
        use_fesd=True,
        step_equilibration=nosnoc.StepEquilibrationMode.HEURISTIC_MEAN,
        cls_discretization=nosnoc.ClsDiscretization.FESD_J,
        cross_comp_mode=nosnoc.CrossComplementarityMode.FE_FE,
        no_initial_impacts=True,
        initial_lambda_normal=0.0,
        initial_Lambda_normal=0.0,
        initial_y_gap=0.0,
        initial_Y_gap=0.0,
        print_level=mpc_cfg.print_level,
    )

def get_mpcc_solver_options(mpc_cfg: DroneCableMPCConfig):
    solver_opts = nosnoc.mpccsol.plugins.reg_homotopy.RegHomotopyOptions()
    solver_opts.homotopy_update_slope = mpc_cfg.homotopy_update_slope
    solver_opts.N_homotopy = mpc_cfg.N_homotopy
    solver_opts.complementarity_tol = mpc_cfg.complementarity_tol
    solver_opts.print_level = mpc_cfg.print_level
    return solver_opts

def get_plant_options(mpc_cfg: DroneCableMPCConfig) -> nosnoc.Options:
    """One control interval of the plant, with ``N_FE_sim`` finite elements."""
    return nosnoc.Options(
        T=1,    # placeholder
        N_stages=1,
        N_finite_elements=mpc_cfg.N_FE_sim,
        n_s=mpc_cfg.n_s,
        rk_scheme=nosnoc.RKScheme.RADAU_IIA,
        use_fesd=True,
        step_equilibration=nosnoc.StepEquilibrationMode.HEURISTIC_MEAN,
        cls_discretization=nosnoc.ClsDiscretization.FESD_J,
        cross_comp_mode=nosnoc.CrossComplementarityMode.FE_FE,
        no_initial_impacts=True,
        print_level=mpc_cfg.print_level,
    )

# =============================================================================
# Reference windowing
# =============================================================================

def sliding_reference_window(x_ref_mission: np.ndarray, k: int, N_horizon: int):
    """
    Extract the prediction-horizon reference at closed-loop step ``k``.

    Returns
    -------
    x_ref_stages : (N_horizon, nx)
        Stage references for p_time_var indices 1..N_horizon.
    x_ref_terminal : (nx,)
        Terminal reference for p_global (end of the window).

    If the window runs past the mission, the last mission knot is held.
    """
    x_ref_mission = np.asarray(x_ref_mission, dtype=float)
    n_knots, nx = x_ref_mission.shape
    last = n_knots - 1

    stages = np.zeros((N_horizon, nx))
    for i in range(N_horizon):
        idx = min(k + 1 + i, last)
        stages[i, :] = x_ref_mission[idx, :]
    x_ref_terminal = x_ref_mission[min(k + N_horizon, last), :].copy()
    return stages, x_ref_terminal

def set_mpc_reference(mpc: nosnoc.rtopt.FullMPC, x_ref_stages: np.ndarray, x_ref_terminal: np.ndarray):
    """Push the sliding window into the FullMPC's underlying OcpSolver."""
    N = x_ref_stages.shape[0]
    mpc.ocp_solver.set_param("p_time_var", (range(1, N + 1),), x_ref_stages)
    mpc.ocp_solver.set_param("p_global", (), x_ref_terminal)

# Horizon length does not shrink. The OCP always keeps N_horizon stages. 
# Near the end, almost the whole window is the final setpoint.

def _last_solve_wall_time(mpc: nosnoc.rtopt.FullMPC) -> float:
    """
    Scalar wall time of the most recent FullMPC update.

    ``RegHomotopy`` stores ``stats['t_wall']`` as a *list* (one entry per
    homotopy NLP). ``FullMPC`` appends that list into ``update_solve_time``,
    so we prefer ``wall_time_total`` when present, otherwise sum the list.
    """
    solver_stats = mpc.ocp_solver.dtp.solver.stats
    if "wall_time_total" in solver_stats:
        return float(solver_stats["wall_time_total"])
    t = solver_stats.get("t_wall", 0.0)
    if isinstance(t, (list, tuple, np.ndarray)):
        return float(np.sum(t))
    return float(t)

# =============================================================================
# Build + closed-loop run
# =============================================================================
def _build_full_mpc(cfg: DroneCableConfig, mpc_cfg: DroneCableMPCConfig):
    """
    Construct ``nosnoc.rtopt.FullMPC``.

    Alternative (not used here): ``nosnoc.rtopt.RTIMPC`` -- real-time iteration
    / SQPCC preparation as in the cart-pole example with ``RTI=True``. Faster
    online, but more moving parts; start with FullMPC until the loop works.
    """
    model = drone_mpc_model(cfg, mpc_cfg)
    opts = get_nosnoc_options(mpc_cfg)
    solver_opts = get_mpcc_solver_options(mpc_cfg)
    mpc_opts = nosnoc.rtopt.FullMPCOptions(
        warmstart=nosnoc.rtopt.WarmstartType.WARMSTART_ALL,
        mpcc_solver_opts=solver_opts,
    )
    mpc = nosnoc.rtopt.FullMPC(model, opts, mpc_opts)
    return mpc

def _build_integrator(cfg: DroneCableConfig, mpc_cfg: DroneCableMPCConfig):
    """
    FESD integrator for one sampling interval under a constant control.

    ``N_sim=1``: apply the MPC control once for ``sampling_time``.
    Alternative: ``N_sim>1`` with repeated ``u`` (cart-pole style) to force
    even finer outer stepping; here we refine with ``N_FE_sim`` instead.
    """
    model = build_mpc_plant_model(cfg, mpc_cfg)
    opts = get_plant_options(mpc_cfg)
    solver_opts = get_mpcc_solver_options(mpc_cfg)
    # Quieter plant solves; still need complementarity.
    integrator_opts = nosnoc.FESDIntegratorOptions(
        T_sim=mpc_cfg.sampling_time,
        N_sim=1,
        solver_opts=solver_opts,
        print_level=mpc_cfg.print_level,
    )
    return nosnoc.Integrator(model, opts, integrator_opts)

def run_closed_loop_mpc(
    cfg: DroneCableConfig | None = None,
    mpc_cfg: DroneCableMPCConfig | None = None,
):
    """
    Run the closed-loop simulation and return trajectories + mpc object.
    """
    cfg = cfg or DroneCableConfig()
    mpc_cfg = mpc_cfg or DroneCableMPCConfig()

    # Build the reference trajectory on the whole mission not just horizon
    x_ref_mission = build_reference_trajectory(
        mpc_cfg.N_mpc,
        cfg.nx,
        start=mpc_cfg.x_init,
        end=mpc_cfg.x_final,
        arc_height=mpc_cfg.arc_height,
    )

    mpc = _build_full_mpc(cfg, mpc_cfg)
    integrator = _build_integrator(cfg, mpc_cfg)

    x_last = np.concatenate([mpc_cfg.x_init, mpc_cfg.v_init])
    X = [x_last.copy()]
    U = []
    t_grid = [0.0]
    converged_flags = []
    solve_times = []

    print("=" * 70)
    print("DRONE_FREE CLOSED-LOOP MPC")
    print("=" * 70)
    print(f"Prediction:  N_horizon={mpc_cfg.N_horizon}, dt={mpc_cfg.sampling_time} s, "
          f"T_pred={mpc_cfg.N_horizon * mpc_cfg.sampling_time:.2f} s")
    print(f"Mission:     N_mpc={mpc_cfg.N_mpc}, T_mission={mpc_cfg.N_mpc * mpc_cfg.sampling_time:.2f} s")
    print(f"Plant:       N_FE_sim={mpc_cfg.N_FE_sim} per control interval")
    print(f"Warmstart:   SHIFT  |  complementarity: FE_FE  |  use_fesd=True")
    print("-" * 70)

    for k in range(mpc_cfg.N_mpc):
        # 1) Sliding reference for this feedback time
        x_ref_stages, x_ref_term = sliding_reference_window(
            x_ref_mission, k, mpc_cfg.N_horizon,
        )
        set_mpc_reference(mpc, x_ref_stages, x_ref_term)

        # 2) Feedback: solve prediction OCP from current plant state
        u = np.asarray(mpc.update(x0=x_last), dtype=float).reshape(-1)
        converged_flags.append(bool(mpc.last_converged))
        solve_t = _last_solve_wall_time(mpc)
        solve_times.append(solve_t)

        # 3) Apply first control to the plant for one sampling interval
        u_sim = u.reshape(1, -1)
        t_ii, x_ii, _, _ = integrator.simulate(x_last, u=u_sim)
        x_last = np.asarray(x_ii[-1], dtype=float).reshape(-1)

        X.append(x_last.copy())
        U.append(u.copy())
        t_grid.append(t_grid[-1] + mpc_cfg.sampling_time)

        status = "ok" if converged_flags[-1] else "FAIL"
        print(
            f"  step {k:3d}/{mpc_cfg.N_mpc - 1}: status={status:4s}  "
            f"t={t_grid[-1]:5.2f}s  "
            f"p=({x_last[0]:+6.3f},{x_last[1]:+6.3f})  "
            f"u=({u[0]:6.3f},{u[1]:6.3f})  "
            f"solve={solve_t:6.2f}s"
        )

        # 4) Preparation: shift previous solution for the next OCP
        #    (cart-pole passes the predicted state; FullMPC.SHIFT ignores the
        #    value and only shifts w -- we still pass it for API parity.)
        mpc.prepare(x_pred=mpc.get_predicted_state())

    x_res = np.vstack(X)
    u_res = np.vstack(U)
    t_res = np.asarray(t_grid, dtype=float)
    t_u = t_res[:-1]  # control applied on [t_k, t_{k+1})

    n_ok = sum(converged_flags)
    print("-" * 70)
    print(f"Converged steps: {n_ok}/{mpc_cfg.N_mpc}")
    if solve_times:
        print(f"Solve time:      mean={np.mean(solve_times):.2f}s  "
              f"max={np.max(solve_times):.2f}s  total={np.sum(solve_times):.1f}s")
    print(f"Final state q:   {x_res[-1, :3]}")
    print(f"Mission end ref: {x_ref_mission[-1]}")
    print(f"Terminal |q| err:{np.linalg.norm(x_res[-1, :3] - x_ref_mission[-1]):.4e}")
    print("=" * 70)

    return {
        "x": x_res,
        "u": u_res,
        "t": t_res,
        "t_u": t_u,
        "x_ref_mission": x_ref_mission,
        "converged": np.asarray(converged_flags, dtype=bool),
        "solve_times": np.asarray(solve_times, dtype=float),
        "mpc": mpc,
        "cfg": cfg,
        "mpc_cfg": mpc_cfg,
    }

# =============================================================================
# Helpepr Functions - Save and plot results
# =============================================================================
def save_mpc_results(result: dict, path: str | None = None):
    path = path or os.path.join(results_path, "drone_mpc_solution.npz")
    mpc_cfg: DroneCableMPCConfig = result["mpc_cfg"]
    np.savez(
        path,
        x=result["x"],
        u=result["u"],
        t=result["t"],
        t_u=result["t_u"],
        x_ref_mission=result["x_ref_mission"],
        converged=result["converged"],
        solve_times=result["solve_times"],
        sampling_time=mpc_cfg.sampling_time,
        N_horizon=mpc_cfg.N_horizon,
        N_mpc=mpc_cfg.N_mpc,
        N_FE=mpc_cfg.N_finite_elements,
        N_FE_sim=mpc_cfg.N_FE_sim,
        max_thrust=mpc_cfg.max_thrust,
    )
    print(f"Saved {path}")
    return path

def build_taut_cable_circle_trajectory(
    N: int,
    nx: int,
    cfg: DroneCableConfig,
    start=None,
    end=None,
) -> np.ndarray:
    """
    Ideal path if the drone stayed on the taut-cable circle
    ``||p - cable_origin|| = cable_length`` (upper arc), using the same
    cosine easing in time as the mission reference.

    Pitch is the path-tangent angle from vertical:
    thrust/body tilt that points along the circle tangent
    ``(-sin θ, cos θ)`` → ``pitch = atan2(-sin θ, cos θ)``.
    """
    if start is None:
        start = np.array([2.0, 0.0, 0.0])
    if end is None:
        end = np.array([-2.0, 0.0, 0.0])
    start = np.asarray(start, dtype=float).reshape(-1)
    end = np.asarray(end, dtype=float).reshape(-1)

    cx, cz = np.asarray(cfg.cable_origin, dtype=float).reshape(-1)[:2]
    L = float(cfg.cable_length)

    # Upper semicircle angles from x-projection (start/end may be inside the
    # circle while slack). arccos: x=+L → 0, x=-L → pi.
    def theta_from_x(px):
        return float(np.arccos(np.clip((px - cx) / L, -1.0, 1.0)))

    theta0 = theta_from_x(start[0])
    thetaf = theta_from_x(end[0])

    def ease(s):
        return (1.0 - np.cos(np.pi * np.clip(s, 0.0, 1.0))) / 2.0

    x_circ = np.zeros((N + 1, nx))
    for k in range(N + 1):
        s = ease(k / N) if N > 0 else 0.0
        theta = theta0 + s * (thetaf - theta0)
        x_circ[k, 0] = cx + L * np.cos(theta)
        x_circ[k, 1] = cz + L * np.sin(theta)
        if nx > 2:
            # Tangent (-sin θ, cos θ); pitch from vertical (0,1).
            x_circ[k, 2] = np.arctan2(-np.sin(theta), np.cos(theta))
    return x_circ

def plot_mpc_results(result: dict):
    cfg = result["cfg"]
    mpc_cfg = result["mpc_cfg"]
    t = result["t"]
    x = result["x"]
    xref = result["x_ref_mission"]
    N = len(t) - 1
    x_circle = build_taut_cable_circle_trajectory(
        N, cfg.nx, cfg, start=mpc_cfg.x_init, end=mpc_cfg.x_final,
    )

    # XZ path with mission ref + taut-cable circle overlay
    fig_xz, ax_xz = plt.subplots(figsize=(6, 6))
    ax_xz.plot(xref[:, 0], xref[:, 1], "--", color="tab:purple", label="Mission ref")
    ax_xz.plot(
        x_circle[:, 0], x_circle[:, 1], "-.", color="tab:green",
        linewidth=2, label="Taut cable circle",
    )
    ax_xz.plot(x[:, 0], x[:, 1], "-", color="tab:blue", linewidth=2, label="Closed-loop")
    ax_xz.plot(x[0, 0], x[0, 1], "o", color="black", zorder=5, label="Start")
    ax_xz.axhline(0.0, color="saddlebrown", linewidth=2, label="Ground")
    plots._draw_cable_reach(ax_xz, cfg)
    pad = 0.3
    xs = np.concatenate([xref[:, 0], x[:, 0], x_circle[:, 0]])
    zs = np.concatenate([xref[:, 1], x[:, 1], x_circle[:, 1]])
    cx, cy = cfg.cable_origin
    ax_xz.set_xlim(min(xs.min(), cx - cfg.cable_length) - pad,
                   max(xs.max(), cx + cfg.cable_length) + pad)
    ax_xz.set_ylim(-0.2, max(zs.max(), cy + cfg.cable_length) + pad)
    ax_xz.set_aspect("equal", adjustable="box")
    ax_xz.set_xlabel("$p_x$ [m]")
    ax_xz.set_ylabel("$p_z$ [m]")
    ax_xz.set_title("MPC path vs mission ref vs taut cable")
    ax_xz.legend(loc="upper right", fontsize=8)
    ax_xz.grid(alpha=0.3)
    fig_xz.tight_layout()
    path_xz = os.path.join(results_path, "mpc_xz_path.png")
    fig_xz.savefig(path_xz, dpi=150)
    print(f"Saved {path_xz}")

    # Control grid for step plot: length N_mpc+1 edges
    t_u_edges = np.concatenate([result["t_u"], [result["t"][-1]]])
    plots.plot_thrusts(
        result["u"],
        t_u_edges,
        mpc_cfg.max_thrust,
        save_path=os.path.join(results_path, "mpc_thrusts.png"),
    )

    # Closed-loop vs mission ref vs taut-cable circle over time
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    labels = [r"$p_x$", r"$p_z$", r"pitch"]
    for i in range(3):
        ax[i].plot(t, x[:, i], "-", color="tab:blue", label="closed-loop")
        ax[i].plot(t, xref[:, i], "--", color="tab:purple", label="mission ref")
        ax[i].plot(
            t, x_circle[:, i], "-.", color="tab:green",
            label="taut cable circle",
        )
        ax[i].set_ylabel(labels[i])
        ax[i].grid(alpha=0.3)
        ax[i].legend(loc="best", fontsize=8)
    ax[-1].set_xlabel("$t$ [s]")
    ax[0].set_title("MPC: closed-loop vs mission ref vs taut cable circle")
    fig.tight_layout()
    path = os.path.join(results_path, "mpc_state_vs_ref.png")
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    gif_path = os.path.join(results_path, "mpc_flight.gif")
    plots.animate_flight(
        result["x"],
        result["t"],
        result["x_ref_mission"],
        cfg,
        save_path=gif_path,
        show=False,
    )
    return fig

def print_design_rationale():
    """Printed once so the decisions live next to the run output."""
    print(
        """
        DESIGN DECISIONS (and alternatives)
        -----------------------------------
        1. FullMPC (full nonlinear MPCC each step), not RTIMPC
        - Why: simplest nosnoc closed-loop path; matches cart-pole with RTI=False.
        - Alt: nosnoc.rtopt.RTIMPC with PreparationStep.SQPCC / FULL for faster
            online solves once FullMPC is trusted.

        2. Local prediction model with p_time_var + p_global terminal
        - Why: open-loop build_drone_cable_model bakes terminal ref as a number;
            MPC needs a sliding terminal. Kept in THIS file so preexisting files
            stay untouched.
        - Alt: modify drone_cable_model to take parametric terminal; or track a
            single setpoint (p_global only) like cart-pole (no arc tracking).

        3. Sliding mission-arc reference window
        - Why: reproduces the open-loop tracking task in closed loop.
        - Alt: setpoint MPC to x_final only; or time-invariant hover regulation.

        4. Shorter prediction horizon (N_horizon=15) than open-loop (50)
        - Why: each feedback solve must be cheaper; shift warm-start helps after
            step 0. Open-loop N is not required online.
        - Alt: longer horizon (more foresight, slower); shorter (faster, myopic).

        5. Stronger Q_terminal than open-loop
        - Why: receding horizon needs a meaningful terminal cost / "cost-to-go".
        - Alt: terminal equality / LQR terminal cost if you linearize around hover.

        6. cross_comp_mode = FE_FE
        - Why: fewer complementarities -> faster MPC (cart-pole does this).
        - Alt: FE_STAGE (more accurate contact coupling, heavier NLP).

        7. use_fesd=True, n_s=2
        - Why: CLS contacts + avoid use_fesd=False forcing implicit Euler n_s=1
            (important for attitude models; harmless but consistent here).
        - Alt: use_fesd=False only for crude debugging (plastic impacts, n_s=1).

        8. Plant = same CLS, N_FE_sim >= N_FE prediction, N_sim=1 per MPC step
        - Why: apply the first optimal control for one sampling_time on a slightly
            finer contact grid (fair closed-loop check).
        - Alt: subdivide with N_sim>1 and kron(u) like cart-pole; or add plant
            mismatch (different mass / delayed u) to stress-test robustness.

        9. WarmstartType.SHIFT
        - Why: standard MPC; reuse previous horizon shifted by one stage.
        - Alt: WARMSTART_ALL (primals+duals, no shift); NONE (cold every time).

        10. Thrust bounds copied from open-loop (+/- max_thrust)
            - Why: do not change physics relative to the existing example.
            - Alt: enforce u >= 0 only (more physical for rotors).
        """
    )

# =============================================================================
# main
# =============================================================================
if __name__ == "__main__":
    # print_design_rationale()

    # Optional: smoke-test with a short mission by editing these two lines.
    mpc_cfg = DroneCableMPCConfig()
    cfg = DroneCableConfig()
    # mpc_cfg.N_mpc = 5          # uncomment for a quick smoke test
    # mpc_cfg.N_horizon = 10
    # mpc_cfg.print_level = 1


    result = run_closed_loop_mpc(cfg, mpc_cfg)
    save_mpc_results(result)
    plot_mpc_results(result)
    plt.show()
