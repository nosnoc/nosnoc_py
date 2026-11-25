"""
Build and solve the 3D free-flyer Crazyflie fly-to-point OCP with `nosnoc`.

Run this file directly for a solve-only smoke test.
"""
import os
import sys

import numpy as np

local_path = os.path.dirname(os.path.realpath(__file__))
helpful_path = os.path.join(local_path, "helpful_code")
sys.path.append(local_path)
sys.path.append(helpful_path)

import nosnoc

from drone_3D_model import (
    Drone3DConfig,
    Drone3DOCPConfig,
    build_drone_3D_model,
    build_drone_3D_model_sim,
    # build_drone_3D_model_quaternion,
)

from drone_3D_solution import load_solution


def get_nosnoc_options(ocp_cfg: Drone3DOCPConfig):
    return nosnoc.Options(
        T=ocp_cfg.N_stages * ocp_cfg.sampling_time,     # total time horizon (could give h instead)
        N_stages=ocp_cfg.N_stages,                      # Nb of control intervals
        N_finite_elements=ocp_cfg.N_finite_elements,    # substeps per control interval for contact resolution
        n_s=ocp_cfg.n_s,                                # Runge-Kutta stages within each finite element
        rk_scheme=nosnoc.RKScheme.RADAU_IIA,
        # FESD is the adaptive step-size machinery
        # use_fesd=False makes nosnoc fall back to implicit Euler (n_s=1) for a CLS: first-order
        # and too inaccurate here (replaying its thrusts misses even a pure climb by ~0.8 m).
        use_fesd=True,                                  # Finite elements length become decision variables
        # Keep each finite element in [0.5 h0, 1.5 h0]. The default (gamma_h = 1) lets h -> 0;
        # with N_finite_elements > 1 the KKT system then degenerates (dual infeasibility ~1e11,
        # IPOPT stalls in the first homotopy step).
        gamma_h_lb=ocp_cfg.gamma_h,
        gamma_h_ub=ocp_cfg.gamma_h,
        step_equilibration=nosnoc.StepEquilibrationMode.HEURISTIC_MEAN,
        cls_discretization=nosnoc.ClsDiscretization.FESD_J,
        cross_comp_mode=nosnoc.CrossComplementarityMode.FE_STAGE,
        # Drone starts on the ground (p_z = 0) at the contact boundary.
        no_initial_impacts=True,
        initial_lambda_normal=0.0,
        initial_Lambda_normal=0.0,
        initial_y_gap=0.0,
        initial_Y_gap=0.0,
        print_level=ocp_cfg.print_level,
    )


def get_solver_options(ocp_cfg: Drone3DOCPConfig):
    solver_opts = nosnoc.mpccsol.plugins.reg_homotopy.RegHomotopyOptions()
    solver_opts.homotopy_update_slope = ocp_cfg.homotopy_update_slope
    solver_opts.N_homotopy = ocp_cfg.N_homotopy
    solver_opts.complementarity_tol = ocp_cfg.complementarity_tol
    solver_opts.print_level = ocp_cfg.print_level
    return solver_opts


def _ease(s: float) -> float:
    """Smooth 0→1 cosine ease (zero derivative at the endpoints)."""
    s = float(np.clip(s, 0.0, 1.0))
    return 0.5 * (1.0 - np.cos(np.pi * s))


def _box_trail_pose(
    p_drone: np.ndarray,
    behind_xy: np.ndarray,
    cable_length: float,
    z_floor: float = 0.0,
) -> np.ndarray:
    """
    Place the point-mass box on (or inside) the cable sphere, trailing behind and
    below the drone. Prefers a taut diagonal; lifts the box off the ground when
    the drone is higher than ``cable_length`` (otherwise ||p-b|| > L is inevitable
    with bz = 0).
    """
    p = np.asarray(p_drone, dtype=float).reshape(3)
    L = float(cable_length)
    behind = np.asarray(behind_xy, dtype=float).reshape(2)
    n = float(np.linalg.norm(behind))
    behind = np.array([0.0, -1.0]) if n < 1e-12 else behind / n

    # Use as much vertical drop as the floor allows; leftover length goes behind.
    v_drop = min(max(p[2] - z_floor, 0.0), 0.95 * L)
    h = float(np.sqrt(max(L**2 - v_drop**2, 0.0)))
    b = np.array(
        [p[0] + behind[0] * h, p[1] + behind[1] * h, p[2] - v_drop],
        dtype=float,
    )

    if b[2] < z_floor:
        dz = p[2] - z_floor
        if dz >= L - 1e-12:
            # Drone too high for a ground box: hang nearly straight below at length L.
            b = np.array([p[0], p[1], p[2] - L], dtype=float)
        else:
            h_max = float(np.sqrt(max(L**2 - dz**2, 0.0)))
            b = np.array(
                [p[0] + behind[0] * h_max, p[1] + behind[1] * h_max, z_floor],
                dtype=float,
            )

    # Final projection onto ||p-b|| <= L (numerical safety).
    diff = p - b
    dist = float(np.linalg.norm(diff))
    if dist > L and dist > 1e-12:
        b = p - (L / dist) * diff
        b[2] = max(b[2], z_floor)
    return b


def build_straight_line_guess(
    ocp_cfg: Drone3DOCPConfig,
    N: int,
    dt: float | None = None,
    cfg: Drone3DConfig | None = None,
) -> np.ndarray:
    """
    Kinematic warm-start from q_init to q_final for the drone+box cable system:
      - eased drone world position; quaternion held at q_init
      - box trails on a (nearly) taut cable behind+below the drone
      - short climb/land blends so the guess matches q_init / q_final exactly
      - velocities from finite differences (ω = 0; identity quat => body v = world dp/dt)

    Returns an (N+1, n_q + n_v) array with x = [q, v].
    """
    cfg = cfg or Drone3DConfig()
    q0 = np.asarray(ocp_cfg.q_init, dtype=float).reshape(-1)
    qf = np.asarray(ocp_cfg.q_final, dtype=float).reshape(-1)
    nv = int(np.asarray(ocp_cfg.v_init).size)
    nq = q0.size
    if dt is None:
        dt = float(ocp_cfg.sampling_time)

    x_guess = np.zeros((N + 1, nq + nv))

    # Horizontal "behind" direction = opposite of the drone's xy travel.
    dxy = qf[0:2] - q0[0:2]
    if float(np.linalg.norm(dxy)) < 1e-9:
        behind_xy = np.array([0.0, -1.0])
    else:
        behind_xy = -dxy / np.linalg.norm(dxy)

    L = float(cfg.cable_length)
    has_box = nq >= 10
    N_climb = max(1, int(getattr(ocp_cfg, "climb_frac", 0.2) * N)) if has_box else 0
    N_land = max(1, int(getattr(ocp_cfg, "land_frac", 0.2) * N)) if has_box else 0
    if has_box and N_climb + N_land >= N:
        N_climb = max(1, N // 5)
        N_land = max(1, N // 5)

    for k in range(N + 1):
        s = _ease(k / N) if N > 0 else 0.0
        q = q0.copy()
        q[0:3] = (1.0 - s) * q0[0:3] + s * qf[0:3]
        q[3:7] = q0[3:7]

        if has_box:
            b_trail = _box_trail_pose(q[0:3], behind_xy, L, z_floor=0.0)
            if k <= N_climb:
                s_b = _ease(k / N_climb)
                q[7:10] = (1.0 - s_b) * q0[7:10] + s_b * b_trail
            elif k >= N - N_land:
                s_b = _ease((k - (N - N_land)) / N_land)
                q[7:10] = (1.0 - s_b) * b_trail + s_b * qf[7:10]
            else:
                q[7:10] = b_trail
            # Linear blends can leave the cable ball; pull box back onto ||p-b|| <= L.
            if 0 < k < N:
                diff = q[0:3] - q[7:10]
                dist = float(np.linalg.norm(diff))
                if dist > L and dist > 1e-12:
                    q[7:10] = q[0:3] - (L / dist) * diff
                    q[9] = max(q[9], 0.0)

        x_guess[k, :nq] = q

    # Force exact endpoints (avoids ease/blend roundoff).
    x_guess[0, :nq] = q0
    x_guess[-1, :nq] = qf

    # Finite-difference world velocities → body linear vel (R = I for identity quat).
    p = x_guess[:, 0:3]
    v_lin = np.zeros_like(p)
    if N >= 1:
        v_lin[1:-1] = (p[2:] - p[:-2]) / (2.0 * dt)
        v_lin[0] = (p[1] - p[0]) / dt
        v_lin[-1] = (p[-1] - p[-2]) / dt
    x_guess[:, nq:nq + 3] = v_lin
    # Angular velocity remains zero (columns nq+3 : nq+6).

    if has_box and nv >= 9:
        b = x_guess[:, 7:10]
        v_box = np.zeros_like(b)
        if N >= 1:
            v_box[1:-1] = (b[2:] - b[:-2]) / (2.0 * dt)
            v_box[0] = (b[1] - b[0]) / dt
            v_box[-1] = (b[-1] - b[-2]) / dt
        x_guess[:, nq + 6:nq + 9] = v_box
    return x_guess


def _apply_initial_guess(solver, opts, x_guess: np.ndarray):
    """
    Warm-start every state decision variable with ``x_guess`` (N+1, n_x), linearly
    interpolated across the finite elements of each stage.

    Every finite element must be set: the ones left untouched keep ``model.x0`` (drone and
    box on the ground), which turns the warm start into a saw-tooth between the guess and
    the origin and leaves the cable constraint violated by ~2 m.

    Contact forces / gaps are deliberately left at the nosnoc defaults (0): warm-starting
    them from this kinematic guess (box weight on ground / cable) made the first homotopy
    step worse (3000 IPOPT iterations without converging vs. ~1800 to converge).
    """
    for ii in range(1, opts.N_stages + 1):
        n_fe = opts.N_finite_elements[ii - 1]
        for jj in range(1, n_fe + 1):
            for kk in range(opts.n_s + 1):
                s = (jj - 1 + kk / opts.n_s) / n_fe
                solver.set("x", (ii, jj, kk), init=(1.0 - s) * x_guess[ii - 1, :] + s * x_guess[ii, :])


def solve_drone_3d_ocp(cfg: Drone3DConfig = None, ocp_cfg: Drone3DOCPConfig = None):
    """
    Build the free-flyer model + OCP, solve it, and return
    ``(solver, x_guess, stats)`` where ``x_guess`` is the warm-start trajectory.
    """
    cfg = cfg or Drone3DConfig()
    ocp_cfg = ocp_cfg or Drone3DOCPConfig()

    # Ensure hover u0 even if the caller constructed ocp_cfg with zeros.
    u_hover = (cfg.mass * cfg.gravity / cfg.nu) * np.ones(cfg.nu)
    ocp_cfg.u_init = np.asarray(u_hover, dtype=float).reshape(-1)

    model = build_drone_3D_model(cfg, ocp_cfg)
    # model = build_drone_3D_model_quaternion(cfg, ocp_cfg)

    opts = get_nosnoc_options(ocp_cfg)
    solver_opts = get_solver_options(ocp_cfg)
    solver = nosnoc.OcpSolver(model, opts, solver_opts)

    x_guess = build_straight_line_guess(
        ocp_cfg, ocp_cfg.N_stages, dt=ocp_cfg.sampling_time, cfg=cfg,
    )
    _apply_initial_guess(solver, opts, x_guess)

    # Hover thrust as a control warm-start (mg / 4 per rotor)
    for ii in range(1, opts.N_stages + 1):
        solver.set("u", (ii,), init=u_hover)

    stats = solver.solve()
    print(f"Solver converged: {stats['converged']}, "
          f"total wall time: {stats['wall_time_total']:.2f} s")

    return solver, x_guess, stats


# ----------------------------------------------- Simulation ------------------------------------------
def get_nosnoc_simulation_options(ocp_cfg: Drone3DOCPConfig):
    return nosnoc.Options(
        T = 1,
        N_stages=1,                      # Nb of control intervals
        N_finite_elements=ocp_cfg.N_FE_sim,    # substeps per control interval for contact resolution
        n_s=ocp_cfg.n_s,                                # Runge-Kutta stages within each finite element
        rk_scheme=nosnoc.RKScheme.RADAU_IIA,
        # FESD is the adaptive step-size machinery
        use_fesd=True,                                  # Finite elements length become decision variables 
        step_equilibration=nosnoc.StepEquilibrationMode.HEURISTIC_MEAN,                       
        cls_discretization=nosnoc.ClsDiscretization.FESD_J,
        cross_comp_mode=nosnoc.CrossComplementarityMode.FE_STAGE,
        no_initial_impacts=True,
        print_level=ocp_cfg.print_level,
    )


def get_default_integrator_options(ocp_cfg: Drone3DOCPConfig):
    solver_opts = nosnoc.mpccsol.plugins.reg_homotopy.RegHomotopyOptions()
    solver_opts.homotopy_update_slope = ocp_cfg.homotopy_update_slope
    solver_opts.N_homotopy = ocp_cfg.N_homotopy
    solver_opts.complementarity_tol = ocp_cfg.complementarity_tol
    solver_opts.print_level = ocp_cfg.print_level
    return nosnoc.FESDIntegratorOptions(
        T_sim=ocp_cfg.N_stages * ocp_cfg.sampling_time,
        N_sim=ocp_cfg.N_stages,
        solver_opts=solver_opts,
        print_level=ocp_cfg.print_level,
    )


def simulate_drone_3d_ocp(sol_path, cfg: Drone3DConfig = None, ocp_cfg: Drone3DOCPConfig = None):
    cfg = cfg or Drone3DConfig()
    ocp_cfg = ocp_cfg or Drone3DOCPConfig()

    sol = load_solution(sol_path)
    u_res = np.asarray(sol["u"], dtype=float)

    x0 = np.asarray(ocp_cfg.x_init, dtype=float).reshape(-1)
    model = build_drone_3D_model_sim(cfg, ocp_cfg)
    opts = get_nosnoc_simulation_options(ocp_cfg)
    integrator_opts = get_default_integrator_options(ocp_cfg)

    integrator = nosnoc.Integrator(model, opts, integrator_opts)
    t_sim, x_sim, t_full, x_full = integrator.simulate(x0=x0, u=u_res)
    return t_sim, x_sim

if __name__ == "__main__":
    solver, x_guess, stats = solve_drone_3d_ocp()
    x_res = solver.get("x")
    ocp_cfg = Drone3DOCPConfig()
    print(f"Objective value: {float(np.asarray(solver.get_objective()).item()):.4f}")
    print(f"Final state: {x_res[-1]}")
    print(f"Target q_final: {ocp_cfg.q_final}")
