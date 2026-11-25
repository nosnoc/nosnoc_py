import casadi as ca
import numpy as np
import pinocchio.casadi as cpin

import nosnoc

from dataclasses import dataclass, field

import sys
from pathlib import Path

LOCAL_PATH = Path(__file__).resolve().parent
ASSETS_PATH = LOCAL_PATH / "assets"
DEFAULT_URDF = ASSETS_PATH / "cf2x.urdf"

# Reuse the existing urdf_layer without modifying it.
sys.path.append(str(LOCAL_PATH.parent.parent / "urdf_layer"))

from urdf_robot_model import UrdfRobotModel  # noqa: E402


# ------------------------------------------------------------------ ellipse-obstacle geometry
# Both obstacles are boxes in the original problem, approximated here by inscribed ellipses
def ellipsoid_params_bottom(cfg):
    """Bottom obstacle: rests on the ground, so the ellipsoid is centered on
    z=0 (not the box's z-midpoint) -- its footprint at z=0 then spans exactly
    the box's base rectangle, and the ground constraints (pz >= 0, bz >= 0)
    discard the lower half. Returns (cx, cy, cz, ax, ay, az)."""
    cx = 0.5 * (cfg.x_min_b + cfg.x_max_b)
    cy = 0.5 * (cfg.y_min_b + cfg.y_max_b)
    cz = 0.0
    ax = 0.5 * (cfg.x_max_b - cfg.x_min_b)
    ay = 0.5 * (cfg.y_max_b - cfg.y_min_b)
    az = cfg.z_max_b
    return cx, cy, cz, ax, ay, az

def ellipsoid_params_top(cfg):
    """Top obstacle: floats, so the ellipsoid is centered on the box's true
    center. Returns (cx, cy, cz, ax, ay, az)."""
    cx = 0.5 * (cfg.x_min_b2 + cfg.x_max_b2)
    cy = 0.5 * (cfg.y_min_b2 + cfg.y_max_b2)
    cz = 0.5 * (cfg.z_min_b2 + cfg.z_max_b2)
    ax = 0.5 * (cfg.x_max_b2 - cfg.x_min_b2)
    ay = 0.5 * (cfg.y_max_b2 - cfg.y_min_b2)
    az = 0.5 * (cfg.z_max_b2 - cfg.z_min_b2)
    return cx, cy, cz, ax, ay, az

def _outside_ellipsoid_expr(pos, cx, cy, cz, a, b, c):
    """>=0 outside (or on) the ellipsoid boundary, <0 inside."""
    return (
        ((pos[0] - cx) / a) ** 2
        + ((pos[1] - cy) / b) ** 2
        + ((pos[2] - cz) / c) ** 2
        - 1.0
    )


def _normalize_quaternion(q_drone):
    """Free-flyer ``q_drone = [xyz, quat]`` with quaternion projected onto the unit sphere.

    No integrator nosnoc offers here preserves ||quat|| = 1 exactly, so we do NOT
    impose it as an equality (with implicit Euler that equality forces omega = 0, i.e. the
    drone can never tilt). Instead every drone-q-dependent term is evaluated at the
    normalized quaternion, which makes the dynamics independent of the (slowly drifting) norm.
    """
    return ca.vertcat(q_drone[0:3], q_drone[3:7] / ca.norm_2(q_drone[3:7]))


# ------------------------------------------------------------------ configuration

def load_drone(urdf_path: Path | str | None = None) -> UrdfRobotModel:
    """
    Load ``cf2x.urdf`` with a free-flying root (xyz + quaternion).

    The URDF itself has no floating joint; ``free_flyer=True`` prepends
    Pinocchio's ``JointModelFreeFlyer``.
    """
    path = Path(urdf_path) if urdf_path is not None else DEFAULT_URDF
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"URDF not found: {path}")
    return UrdfRobotModel(path, free_flyer=True)

@dataclass
class Drone3DConfig:
    robot: UrdfRobotModel = load_drone()
    # Configuration / velocity sizes: free-flyer (7/6) + point-mass box (3/3).
    nq: int = robot.n_q + 3          # [xyz, quat(4), box_xyz]
    nv: int = robot.n_v + 3          # [v_lin_body(3), omega_body(3), v_box_world(3)]
    nu: int = 4                      # controls: rotor thrusts

    mass: float = 0.027              # from URDF <mass>
    mass_box: float = 0.010          # point-mass box [kg]
    prop_xy: float = 0.028           # |prop frame x|=|y|; equals arm/sqrt(2)
    torque_coeff: float = 7.94e-12 / 3.16e-10   # km/kf → yaw torque per thrust [m]
    arm: float = 0.0397                     # distance from the drone's center of mass to each rotor
    gravity: float = 9.81

    max_thrust: float = 0.15     # each rotor thrust is constrained to [0, max_thrust]

    cable_length: float = 0.43         # length of the cable connecting the drone to the box

    # # bottom obstacle (rests on the ground: z in [0, z_max_b])
    # x_min_b: float = -2.0
    # x_max_b: float = 2.0
    # y_min_b: float = -2.0
    # y_max_b: float = 2.0
    # z_max_b: float = 0.5

    # # top obstacle -- floating, not resting on the ground: z in [z_min_b2, z_max_b2]
    # x_min_b2: float = -2.0
    # x_max_b2: float = 2.0
    # y_min_b2: float = -2.0
    # y_max_b2: float = 2.0
    # z_min_b2: float = 0.825
    # z_max_b2: float = 2.0

@dataclass
class Drone3DOCPConfig:
    """
    Discretization, cost, initial/target state and solver settings for the tracking OCP.
    """
    sampling_time: float = 0.1
    N_stages: int = 60           # control horizon length; T = N_stages * sampling_time = 5 s
    n_s: int = 2                 # Runge-Kutta stages per finite element (only used with use_fesd=True)
    N_finite_elements: int = 2   # N_FE finite elements per control stage
    gamma_h: float = 0.5         # FE length bounds: (1-gamma_h) h0 <= h <= (1+gamma_h) h0

    # Try fesd off Ns= 1 NFE = 1 
    # `nosnoc` homotopy solver settings
    homotopy_update_slope: float = 0.2      # 0.1
    N_homotopy: int = 12                    # 5 stops at sigma ~ 1e-3, short of complementarity_tol
    complementarity_tol: float = 1e-4       # 1e-6 is infeasible with the box (fails at sigma ~1e-5)
    print_level: int = 3

    # Simulation settings
    N_FE_sim: int = 2

    # Ground contact is modeled as perfectly inelastic (e = 0).
    restitution: float = 0.0

    # Running / terminal costs on q (10) and v (9), and 4 rotor thrusts.
    # q = [x, y, z, qx, qy, qz, qw, bx, by, bz] — box weights left at 0 for fly-to-point.
    Q: np.ndarray = field(default_factory=lambda: np.diag(
        [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    ))
    Q_terminal_q: np.ndarray = field(default_factory=lambda: np.diag(
        [200.0, 200.0, 200.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0]
    ))
    Q_terminal_v: np.ndarray = field(default_factory=lambda: np.diag(
        [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    ))
    R: np.ndarray = field(default_factory=lambda: np.diag([0.05, 0.05, 0.05, 0.05]))
    # Running cost on body angular velocity
    W_omega: float = 10.0
    # Soft pull of ||quat|| towards 1 (replaces the hard equality, see _normalize_quaternion).
    W_quat_norm: float = 1.0

    cfg = Drone3DConfig()
    robot = cfg.robot
    # Drone at origin / identity; box on the ground 0.3 m behind (cable slack: 0.3 < 0.43).
    q_init = np.concatenate([robot.q_neutral.copy(), np.array([0.0, -0.3, 0.0])])
    v_init = np.zeros(cfg.nv)
    x_init = np.concatenate([q_init, v_init])
    # Hover thrust (drone-only mg/4) — cable may go slack, same as planar drone_box.
    u_init = (cfg.mass * cfg.gravity / cfg.nu) * np.ones(cfg.nu)

    # Fly-to-point: drone to (0, 2, 1). Box must sit on the cable sphere
    # (||p-b|| <= L): with pz=1 > L=0.43 the box cannot stay on the ground.
    q_final = np.concatenate([robot.q_neutral.copy(), np.zeros(3)])
    q_final[0:3] = np.array([0.0, 2.0, 1.0])
    # Trailing pose: mostly below, leftover length behind in -y (matches flight direction).
    _L = cfg.cable_length
    _v_drop = min(0.95 * _L, q_final[2])
    _h = float(np.sqrt(max(_L**2 - _v_drop**2, 0.0)))
    q_final[7:10] = np.array([q_final[0], q_final[1], q_final[2] - cfg.cable_length])
    v_final = np.zeros(cfg.nv)
    x_final = np.concatenate([q_final, v_final])

    # Warm-start shape: blend from true endpoints onto a taut trailing cable.
    climb_frac: float = 0.2
    land_frac: float = 0.2

# ------------------------------------------------------------------ initial guess / reference

# def build_initial_guess_through_gap(cfg: Drone3DConfig, ocp_cfg: Drone3DOCPConfig, N):
    # """
    # Kinematic guess (positions only -- not meant to satisfy the dynamics)

    # Returns an (N+1, nq) array; only columns 0,1 (drone p_x,p_z) and 3,4 (box b_x,b_z) are set,
    # column 2 (pitch) stays 0.
    # """
    # x_guess = np.zeros((N + 1, cfg.nq))

    # px0, pz0 = ocp_cfg.x_init[0], ocp_cfg.x_init[1]
    # bx0, bz0 = ocp_cfg.x_init[3], ocp_cfg.x_init[4]
    # bx_f, bz_f = ocp_cfg.x_final[3], ocp_cfg.x_final[4]

    # cable_length = cfg.cable_length
    # gap_height = cfg.z_min_b2 - cfg.z_max_b
    # wall_margin = ocp_cfg.wall_margin

    # if ocp_cfg.guess_trail_mode == "level":
    #     v_offset = 0.0
    #     h_offset = cable_length
    #     z_drone_cruise = 0.5 * (cfg.z_max_b + cfg.z_min_b2)
    # elif ocp_cfg.guess_trail_mode == "diagonal":
    #     v_offset = min(gap_height - 2.0 * wall_margin, 0.95 * cable_length)
    #     v_offset = max(v_offset, 0.0)
    #     h_offset = np.sqrt(max(cable_length**2 - v_offset**2, 0.0))
    #     box_z_cruise = cfg.z_max_b + wall_margin
    #     z_drone_cruise = box_z_cruise + v_offset
    # else:
    #     raise ValueError(f"Unknown ocp_cfg.guess_trail_mode: {ocp_cfg.guess_trail_mode!r}")

    # # Drone's own end p_x so the box, trailing by h_offset, lands on bx_f.
    # px_f = bx_f + h_offset

    # N_climb = max(1, int(ocp_cfg.climb_frac * N))
    # N_land = max(1, int(ocp_cfg.land_frac * N))
    # N_cruise = N - N_climb - N_land
    # if N_cruise < 1:
    #     raise ValueError("Horizon too short for climb + cruise + land phases.")

    # def ease(s):
    #     return (1.0 - np.cos(np.pi * np.clip(s, 0.0, 1.0))) / 2.0

    # for k in range(N + 1):
    #     if k <= N_climb:
    #         s = k / N_climb
    #         drone_px = px0
    #         drone_pz = ease(s) * z_drone_cruise
    #     elif k <= N_climb + N_cruise:
    #         s = (k - N_climb) / N_cruise
    #         drone_px = px0 + ease(s) * (px_f - px0)
    #         drone_pz = z_drone_cruise
    #     else:
    #         s = (k - N_climb - N_cruise) / N_land
    #         drone_px = px_f
    #         drone_pz = (1.0 - ease(s)) * z_drone_cruise

    #     x_guess[k, 0] = drone_px
    #     x_guess[k, 1] = drone_pz

    #     # The box's target here is always "trailing the drone on a taut diagonal cable"
    #     # (trail_bx/trail_bz), evaluated at THIS knot's own drone position -- since the drone's
    #     # own trajectory is already continuous across the climb/cruise/land phase boundaries,
    #     # this target is continuous too. Only during climb/land do we blend the box smoothly
    #     # between its real endpoint (x_init/x_final) and that trailing target, so the guess still
    #     # starts/ends exactly on the actual boundary conditions.
    #     trail_bx = drone_px - h_offset
    #     # Floored at the ground: during climb/land the drone hasn't reached z_drone_cruise yet,
    #     # so drone_pz - v_offset can dip below 0, which would target the box underground.
    #     trail_bz = max(drone_pz - v_offset, 0.0)

    #     if k <= N_climb:
    #         s = k / N_climb
    #         box_px = (1.0 - ease(s)) * bx0 + ease(s) * trail_bx
    #         box_pz = (1.0 - ease(s)) * bz0 + ease(s) * trail_bz
    #     elif k <= N_climb + N_cruise:
    #         box_px = trail_bx
    #         box_pz = trail_bz
    #     else:
    #         s = (k - N_climb - N_cruise) / N_land
    #         box_px = (1.0 - ease(s)) * trail_bx + ease(s) * bx_f
    #         box_pz = (1.0 - ease(s)) * trail_bz + ease(s) * bz_f

    #     x_guess[k, 3] = box_px
    #     x_guess[k, 4] = box_pz

    # return x_guess

# ------------------------------------------------------------------ model

def build_drone_3D_model(cfg: Drone3DConfig, ocp_cfg: Drone3DOCPConfig):
    """
        Free-flying 3D Crazyflie towing a point-mass box on a cable.

        Physics:
            q = (q_drone, q_box) in R^{10},  q_drone = (xyz, quat), q_box = box xyz
            v = (v_drone, v_box) in R^{9},   v_drone = body twist (6), v_box = world vel (3)
            control u in R^4                 (rotor thrusts along body +z)
            q_dot = N(q) v
            M(q) v_dot = f_v(q, v, u) + J_n lambda_n

        Contacts (n_c = 3):
            f_c = (p_z, b_z, L - ||p - b||)  -- drone ground, box ground, cable

        Unit quaternion:
            soft + normalize-in-dynamics (see _normalize_quaternion); not a hard equality.
    """
    nu = cfg.nu
    robot = cfg.robot

    # ------------------------------------------------------------------ states / controls
    q_drone = robot.q                          # SX (7)
    q_box = ca.SX.sym("q_box", 3)              # world xyz of the point-mass box
    q = ca.vertcat(q_drone, q_box)             # (10)

    v_drone = robot.v                          # SX (6)
    v_box = ca.SX.sym("v_box", 3)              # world linear velocity of the box
    v = ca.vertcat(v_drone, v_box)             # (9)

    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)                     # 4 rotor thrusts [N]

    q_drone_n = _normalize_quaternion(q_drone)
    q_n = ca.vertcat(q_drone_n, q_box)

    # ------------------------------------------------------------------ rigid body dynamics
    # Drone free-flyer block from Pinocchio, evaluated at the normalized quaternion.
    M_drone = ca.substitute(robot.M, q_drone, q_drone_n)   # (6, 6)
    N_drone = ca.substitute(robot.N, q_drone, q_drone_n)   # (7, 6)

    # Point-mass box in the WORLD frame: M_box = m I, N_box = I.
    M = ca.diagcat(M_drone, cfg.mass_box * ca.SX.eye(3))   # (9, 9)
    N = ca.blockcat([
        [N_drone, ca.SX.zeros(7, 3)],
        [ca.SX.zeros(3, 6), ca.SX.eye(3)],
    ])                                                     # (10, 9)

    # Actuation wrench in BODY frame (Pinocchio freeflyer convention).
    f_thrust_body = ca.vertcat(0, 0, u[0] + u[1] + u[2] + u[3])

    a = cfg.prop_xy
    tau_x = a * (-u[0] - u[1] + u[2] + u[3])
    tau_y = a * (-u[0] + u[1] + u[2] - u[3])
    c_tf = cfg.torque_coeff
    tau_z = c_tf * (u[0] - u[1] + u[2] - u[3])
    tau_body = ca.vertcat(tau_x, tau_y, tau_z)

    tau_ext = ca.vertcat(f_thrust_body, tau_body)  # length 6
    # Pinocchio bias b(q,v) = Coriolis/centrifugal + gravity for the free-flyer.
    # M v_dot + b = tau_ext  =>  f_v_drone = tau_ext - b for nosnoc.
    b = cpin.nonLinearEffects(
        robot.casadi_model, robot.casadi_data, q_drone_n, v_drone,
    )
    f_v_drone = tau_ext - b
    # Box: only gravity in the smooth force; ground/cable enter via J_n lambda.
    f_v_box = ca.vertcat(0, 0, -cfg.mass_box * cfg.gravity)
    f_v = ca.vertcat(f_v_drone, f_v_box)

    # ------------------------------------------------------------------ contact gap functions
    f_c_ground_drone = q[2]   # p_z >= 0
    f_c_ground_box = q[9]     # b_z >= 0  (q = [xyz(3), quat(4), box(3)])
    diff = q[0:3] - q[7:10]
    dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)
    f_c_cable = cfg.cable_length - dist

    f_c = ca.vertcat(f_c_ground_drone, f_c_ground_box, f_c_cable)

    # ------------------------------------------------------------------ obstacle-avoidance path constraints
    
    # clear_drone_bottom = outside_ellipsoid_expr(q[0:3], ellipsoid_params_bottom(cfg))
    # clear_drone_top = _outside_ellipsoid_expr(q[0:3], ellipsoid_params_top(cfg))
    # # clear_box_bottom = self._outside_ellipsoid_expr(q[7:10], ellipsoid_params_bottom(cfg))
    # # clear_box_top = _outside_ellipsoid_expr(q[7:10], ellipsoid_params_top(cfg))
    # g_path = ca.vertcat(
    #     clear_drone_bottom,
    #     clear_drone_top,
    #     # clear_box_bottom,
    #     # clear_box_top,
    # )

    # ------------------------------------------------------------------ cost: fly to fixed (q_final, v_final)
    q_ref = ca.DM(ocp_cfg.q_final)
    v_ref = ca.DM(ocp_cfg.v_final)
    u_hover = (cfg.mass * cfg.gravity / nu) * ca.DM.ones(nu)
    omega = v_drone[3:6]

    f_q = (q_n - q_ref).T @ ocp_cfg.Q @ (q_n - q_ref) \
        + (u - u_hover).T @ ocp_cfg.R @ (u - u_hover) \
        + ocp_cfg.W_omega * ca.dot(omega, omega) \
        + ocp_cfg.W_quat_norm * robot.g_unit_norm ** 2
    f_q_T = (q_n - q_ref).T @ ocp_cfg.Q_terminal_q @ (q_n - q_ref) \
        + (v - v_ref).T @ ocp_cfg.Q_terminal_v @ (v - v_ref)

    # ------------------------------------------------------------------ bounds / initial state
    lbu = np.zeros(nu)
    ubu = np.full(nu, cfg.max_thrust)
    x0 = np.asarray(ocp_cfg.x_init, dtype=float).reshape(-1)

    model = nosnoc.model.Cls(
        x=x, q=q, v=v, N=N,
        u=u, lbu=lbu, ubu=ubu, u0=ocp_cfg.u_init,
        x0=x0,
        M=M,
        f_v=f_v,
        f_c=f_c,
        e=ocp_cfg.restitution,
        mu=0.0,
        f_q=f_q,
        f_q_T=f_q_T,
        name="drone_3d_box_cable",
    )
    return model

def build_drone_3D_model_quaternion(cfg: Drone3DConfig, ocp_cfg: Drone3DOCPConfig):
    """
    Drone-only free-flyer with hard ``||quat|| = 1`` path equality.

    Kept for experiments; not updated for the box/cable. Prefer
    ``build_drone_3D_model`` (soft + normalize) for the drone+box problem.
    Cost matrices here still assume the 10/9 drone+box sizes in ``ocp_cfg``,
    so call this only with a matching drone-only config.
    """
    nu = cfg.nu
    robot = cfg.robot

    # ------------------------------------------------------------------ states / controls
    q = robot.q
    v = robot.v
    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)   # 4 rotor thrusts [N]

    # ------------------------------------------------------------------ rigid body dynamics
    M = robot.M
    N = robot.N

    # Actuation wrench in BODY frame (Pinocchio freeflyer convention).
    f_thrust_body = ca.vertcat(0, 0, u[0] + u[1] + u[2] + u[3])

    a = cfg.prop_xy
    tau_x = a * (-u[0] - u[1] + u[2] + u[3])
    tau_y = a * (-u[0] + u[1] + u[2] - u[3])
    c_tf = cfg.torque_coeff
    tau_z = c_tf * (u[0] - u[1] + u[2] - u[3])
    tau_body = ca.vertcat(tau_x, tau_y, tau_z)

    tau_ext = ca.vertcat(f_thrust_body, tau_body)  # length n_v = 6
    # Pinocchio bias b(q,v) = Coriolis/centrifugal + gravity.
    # M v_dot + b = tau_ext  =>  f_v = tau_ext - b for nosnoc.
    b = cpin.nonLinearEffects(robot.casadi_model, robot.casadi_data, q, v)
    f_v = tau_ext - b

    # ------------------------------------------------------------------ contact gap functions
    f_c_ground_drone = q[2]  # p_z >= 0
    # f_c_ground_box = q[4]    # b_z >= 0
    # fc_ground = ca.vertcat(f_c_ground_drone, f_c_ground_box)
     # diff = q[0:2] - q[3:5]
    # dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)  # regularized distance, matches the original model
    # f_c_cable = cfg.cable_length - dist

    # f_c = ca.vertcat(f_c_ground_drone, f_c_ground_box, f_c_cable)  # n_c = 3

    # ------------------------------------------------------------------ obstacle-avoidance path constraints
    
    # clear_drone_bottom = outside_ellipsoid_expr(q[0:3], ellipsoid_params_bottom(cfg))
    # clear_drone_top = _outside_ellipsoid_expr(q[0:3], ellipsoid_params_top(cfg))
    # # clear_box_bottom = self._outside_ellipsoid_expr(q[7:10], ellipsoid_params_bottom(cfg))
    # # clear_box_top = _outside_ellipsoid_expr(q[7:10], ellipsoid_params_top(cfg))
    # g_path = ca.vertcat(
    #     clear_drone_bottom,
    #     clear_drone_top,
    #     # clear_box_bottom,
    #     # clear_box_top,
    # )

    # ------------------------------------------------------------------ unit-quaternion equality (from UrdfRobotModel)
    g_path = robot.g_unit_norm  # ||quat||^2 - 1
    n_g_unit = int(g_path.numel())
    lbg_path = np.zeros(n_g_unit)
    ubg_path = np.zeros(n_g_unit)

    # ------------------------------------------------------------------ cost: fly to fixed (q_final, v_final)
    q_ref = ca.DM(ocp_cfg.q_final)
    v_ref = ca.DM(ocp_cfg.v_final)
    u_hover = (cfg.mass * cfg.gravity / nu) * ca.DM.ones(nu)
    omega = v[3:6]

    f_q = (q - q_ref).T @ ocp_cfg.Q @ (q - q_ref) \
        + (u - u_hover).T @ ocp_cfg.R @ (u - u_hover) \
        + ocp_cfg.W_omega * ca.dot(omega, omega)
    f_q_T = (q - q_ref).T @ ocp_cfg.Q_terminal_q @ (q - q_ref) \
        + (v - v_ref).T @ ocp_cfg.Q_terminal_v @ (v - v_ref)

    # ------------------------------------------------------------------ bounds / initial state
    lbu = np.zeros(nu)
    ubu = np.full(nu, cfg.max_thrust)
    x0 = np.asarray(ocp_cfg.x_init, dtype=float).reshape(-1)

    model = nosnoc.model.Cls(
        x=x, q=q, v=v, N=N,
        u=u, lbu=lbu, ubu=ubu, u0=ocp_cfg.u_init,
        x0=x0,
        # lbx=robot.lbx, ubx=robot.ubx,
        M=M,
        f_v=f_v,
        f_c=f_c_ground_drone,
        e=ocp_cfg.restitution,
        mu=0.0,
        g_path=g_path, lbg_path=lbg_path, ubg_path=ubg_path,
        f_q=f_q,
        f_q_T=f_q_T,
        name="drone_3d_fly_to_point",
    )
    return model

def build_drone_3D_model_sim(cfg: Drone3DConfig, ocp_cfg: Drone3DOCPConfig):
    """
        Simulation twin of ``build_drone_3D_model`` (same drone+box+cable dynamics,
        no stage cost).
    """
    nu = cfg.nu
    robot = cfg.robot

    q_drone = robot.q
    q_box = ca.SX.sym("q_box", 3)
    q = ca.vertcat(q_drone, q_box)

    v_drone = robot.v
    v_box = ca.SX.sym("v_box", 3)
    v = ca.vertcat(v_drone, v_box)

    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)

    q_drone_n = _normalize_quaternion(q_drone)

    M_drone = ca.substitute(robot.M, q_drone, q_drone_n)
    N_drone = ca.substitute(robot.N, q_drone, q_drone_n)
    M = ca.diagcat(M_drone, cfg.mass_box * ca.SX.eye(3))
    N = ca.blockcat([
        [N_drone, ca.SX.zeros(7, 3)],
        [ca.SX.zeros(3, 6), ca.SX.eye(3)],
    ])

    f_thrust_body = ca.vertcat(0, 0, u[0] + u[1] + u[2] + u[3])
    a = cfg.prop_xy
    tau_x = a * (-u[0] - u[1] + u[2] + u[3])
    tau_y = a * (-u[0] + u[1] + u[2] - u[3])
    c_tf = cfg.torque_coeff
    tau_z = c_tf * (u[0] - u[1] + u[2] - u[3])
    tau_body = ca.vertcat(tau_x, tau_y, tau_z)
    tau_ext = ca.vertcat(f_thrust_body, tau_body)

    b = cpin.nonLinearEffects(
        robot.casadi_model, robot.casadi_data, q_drone_n, v_drone,
    )
    f_v = ca.vertcat(tau_ext - b, ca.vertcat(0, 0, -cfg.mass_box * cfg.gravity))
    # ------------------------------------------------------------------ contact gap functions
    f_c_ground_drone = q[2]
    f_c_ground_box = q[9]
    diff = q[0:3] - q[7:10]
    dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)
    f_c_cable = cfg.cable_length - dist
    f_c = ca.vertcat(f_c_ground_drone, f_c_ground_box, f_c_cable)

    # ------------------------------------------------------------------ bounds / initial state
    lbu = np.zeros(nu)
    ubu = np.full(nu, cfg.max_thrust)
    x0 = np.asarray(ocp_cfg.x_init, dtype=float).reshape(-1)

    model = nosnoc.model.Cls(
        x=x, q=q, v=v, N=N,
        u=u, lbu=lbu, ubu=ubu, u0=ocp_cfg.u_init,
        x0=x0,
        M=M,
        f_v=f_v,
        f_c=f_c,
        e=ocp_cfg.restitution,
        mu=0.0,
        name="drone_3d_box_cable_sim",
    )
    return model
