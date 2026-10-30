import casadi as ca
import numpy as np

import nosnoc

from dataclasses import dataclass, field


def build_reference_trajectory(
    N,
    nx,
    start=None,
    end=None,
    arc_height=None,
):
    """
    Reference trajectory: a single upward arc in the (p_x, p_z) plane.

    Default is a semicircle from ``(2, 0)`` to ``(-2, 0)`` through ``(0, arc_height)``,
    with pitch held at 0. ``arc_height`` defaults to half the horizontal span (radius 2 →
    apex at z = 2).
    """
    if start is None:
        start = np.array([2.0, 0.0, 0.0])
    if end is None:
        end = np.array([-2.0, 0.0, 0.0])
    start = np.asarray(start, dtype=float).reshape(-1)
    end = np.asarray(end, dtype=float).reshape(-1)

    x_ref = np.zeros((N + 1, nx))

    # Circular arc in the xz-plane centered on the midpoint of start/end (on the ground).
    # Angle runs from 0 (start) to pi (end); apex at angle = pi/2.
    mid_x = 0.5 * (start[0] + end[0])
    radius = 0.5 * abs(end[0] - start[0])
    if radius <= 0.0:
        raise ValueError("start and end must have different p_x for an arc.")
    if arc_height is None:
        arc_height = radius
    # Scale vertical radius so the apex height is `arc_height` (horizontal radius unchanged).
    radius_z = float(arc_height)

    def ease(s):
        """Smooth (cosine) 0 -> 1 easing along the arc parameter."""
        return (1.0 - np.cos(np.pi * np.clip(s, 0.0, 1.0))) / 2.0

    for k in range(N + 1):
        s = ease(k / N) if N > 0 else 0.0
        angle = np.pi * s  # 0 -> pi
        # From +x toward -x through +z (counter-clockwise from the positive x-axis).
        x_ref[k, 0] = mid_x + radius * np.cos(angle)
        x_ref[k, 1] = radius_z * np.sin(angle)
        if nx > 2:
            x_ref[k, 2] = 0.0  # pitch reference

    # Snap endpoints exactly (easing / float noise).
    x_ref[0, : min(nx, start.size)] = start[: min(nx, start.size)]
    x_ref[-1, : min(nx, end.size)] = end[: min(nx, end.size)]

    return x_ref


@dataclass
class DroneCableConfig:
    """Physical parameters of the planar drone and the cable that tethers it to the ground."""
    nx: int = 3         # state : (p_x, p_z, pitch)
    nu: int = 2         # controls: (f_left, f_right) rotor thrusts

    mass: float = 0.5   # drone mass [kg]
    inertia: float = 0.04
    d: float = 0.2                     # distance from the center of mass to each rotor
    gravity: float = 9.81

    cable_length: float = 2.5         # length of the cable tethering the drone to the ground
    cable_origin: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))

@dataclass
class DroneCableOCPConfig:
    """
    Discretization, cost and solver settings for the tracking OCP.
    """
    cfg = DroneCableConfig()
    sampling_time: float = 0.15
    N_stages: int = 50           # control horizon length; T = N_stages * sampling_time = 7.5 s
    # sampling_time: float = 0.08
    # N_stages: int = 100           # control horizon length; T = N_stages * sampling_time = 7.5 s
    n_s: int = 2                 # Runge-Kutta stages per finite element
    N_finite_elements: int = 2   # N_FE finite elements per control stage
    
    # `nosnoc` homotopy solver settings
    homotopy_update_slope: float = 0.2      # 0.1
    N_homotopy: int = 12                    # 100
    complementarity_tol: float = 1e-6
    print_level: int = 3

    # Simulation settings
    N_FE_sim: int = 8


    max_thrust: float = 15.0     # each rotor thrust is constrained to [0, max_thrust]

    # Both contacts (ground and cable) are modeled as perfectly inelastic (e = 0)
    restitution: float = 0.0

    # Running and terminal cost weights
    Q: np.ndarray = field(default_factory=lambda: np.diag([100.0, 100.0, 1.0]))
    Q_terminal: np.ndarray = field(default_factory=lambda: np.diag([1.0, 1.0, 1.0]))
    R: np.ndarray = field(default_factory=lambda: np.diag([0.01, 0.01]))

    x_init: np.ndarray = field(default_factory=lambda: np.array([2.0, 0.0, 0.0]))
    x_final: np.ndarray = field(default_factory=lambda: np.array([-2.0, 0.0, 0.0]))
    v_init: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    u_init = 0.5 * cfg.mass * cfg.gravity * np.ones(cfg.nu)

def build_drone_cable_model(cfg: DroneCableConfig, ocp_cfg: DroneCableOCPConfig, x_ref_T_val: np.ndarray):
    """
    Build Planar "drone tethered to the ground by a cable" as a `nosnoc.model.Cls`
    
        Physics:
            state   x = (q, v),  q = (p_x, p_z, pitch),  v = (v_x, v_z, v_pitch)   [n_q = n_v = 3]
            control u = (f_left, f_right)                                        [rotor thrusts >= 0]

            M(q) v_dot = f_v(q, v, u) + J_normal(q) @ lambda_normal

        with M = diag(mass, mass, inertia) constant, and two unilateral contacts stacked in
        `f_c = (f_c_ground, f_c_cable)`

    """
    nx, nu = cfg.nx, cfg.nu

    # ------------------------------------------------------------------ states / controls
    q = ca.SX.sym("q", nx)   # (p_x, p_z, pitch)
    v = ca.SX.sym("v", nx)   # (v_x, v_z, v_pitch)
    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)   # (f_left, f_right)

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
    f_c_ground = q[1]  # p_z >= 0

    diff = q[0:2] - ca.DM(cfg.cable_origin)
    dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)  # regularized distance
    f_c_cable = cfg.cable_length - dist  # cable_length - dist >= 0

    f_c = ca.vertcat(f_c_ground, f_c_cable)  # n_c = 2: [ground, cable]

    # ------------------------------------------------------------------ reference-tracking cost
    # Time-varying stage reference: one numeric value per control stage
    x_ref = ca.SX.sym("x_ref", nx)

    # NOTE: the cost only tracks the position/pitch reference `q` (Q, Q_terminal are 3x3);
    # velocity is not penalized directly, only regularized indirectly through the control-effort term below.
    u_hover = 0.5 * cfg.mass * cfg.gravity * ca.DM.ones(nu)  # hover thrust, split across rotors
    f_q = (q - x_ref).T @ ocp_cfg.Q @ (q - x_ref) + (u - u_hover).T @ ocp_cfg.R @ (u - u_hover)
    # Terminal reference is a numeric constant, see the module docstring.
    f_q_T = (q - ca.DM(x_ref_T_val)).T @ ocp_cfg.Q_terminal @ (q - ca.DM(x_ref_T_val))

    # ------------------------------------------------------------------ bounds / initial state
    lbu = np.full(nu, -ocp_cfg.max_thrust)
    ubu = np.full(nu, ocp_cfg.max_thrust)
    x0 = np.concatenate([ocp_cfg.x_init, ocp_cfg.v_init])

    model = nosnoc.model.Cls(
        x=x,
        u=u, lbu=lbu, ubu=ubu, u0=ocp_cfg.u_init,
        x0=x0,
        M=M,
        f_v=f_v,
        # f_c=f_c_ground,
        f_c=f_c,
        e=ocp_cfg.restitution,
        mu=0.0,  # frictionless contacts
        p_time_var=x_ref, p_time_var_val=np.zeros(nx),   # overwritten per stage before solving
        f_q=f_q,
        f_q_T=f_q_T,
        name="drone_ground_cable",
    )
    return model

def build_drone_cable_model_sim(cfg: DroneCableConfig, ocp_cfg: DroneCableOCPConfig):
    """
    Build Planar "drone tethered to the ground by a cable" as a `nosnoc.model.Cls`
    
        Physics:
            state   x = (q, v),  q = (p_x, p_z, pitch),  v = (v_x, v_z, v_pitch)   [n_q = n_v = 3]
            control u = (f_left, f_right)                                        [rotor thrusts >= 0]

            M(q) v_dot = f_v(q, v, u) + J_normal(q) @ lambda_normal

        with M = diag(mass, mass, inertia) constant, and two unilateral contacts stacked in
        `f_c = (f_c_ground, f_c_cable)`

    """
    nx, nu = cfg.nx, cfg.nu

    # ------------------------------------------------------------------ states / controls
    q = ca.SX.sym("q", nx)   # (p_x, p_z, pitch)
    v = ca.SX.sym("v", nx)   # (v_x, v_z, v_pitch)
    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)   # (f_left, f_right)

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
    f_c_ground = q[1]  # p_z >= 0

    diff = q[0:2] - ca.DM(cfg.cable_origin)
    dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)  # regularized distance
    f_c_cable = cfg.cable_length - dist  # cable_length - dist >= 0

    f_c = ca.vertcat(f_c_ground, f_c_cable)  # n_c = 2: [ground, cable]

   
    # ------------------------------------------------------------------ bounds / initial state
    lbu = np.full(nu, -ocp_cfg.max_thrust)
    ubu = np.full(nu, ocp_cfg.max_thrust)
    x0 = np.concatenate([ocp_cfg.x_init, ocp_cfg.v_init])

    model = nosnoc.model.Cls(
        x=x,
        u=u, lbu=lbu, ubu=ubu, u0=ocp_cfg.u_init,
        x0=x0,
        M=M,
        f_v=f_v,
        # f_c=f_c_ground,
        f_c=f_c,
        e=ocp_cfg.restitution,
        mu=0.0,  # frictionless contacts
        # f_q=0, f_q_T=0,
        name="drone_ground_cable_sim",
    )
    return model
