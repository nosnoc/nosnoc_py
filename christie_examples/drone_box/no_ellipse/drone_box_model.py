import casadi as ca
import numpy as np

import nosnoc

from dataclasses import dataclass, field


# ------------------------------------------------------------------ configuration

@dataclass
class DroneBoxConfig:
    nx: int = 5          # state: (p_x, p_z, pitch, b_x, b_z) -- drone pose + box position
    nu: int = 2          # controls: (f_left, f_right) rotor thrusts

    mass_d: float = 0.5  # drone mass [kg]
    mass_b: float = 0.1  # box mass [kg]
    inertia: float = 0.04
    d: float = 0.2                     # distance from the drone's center of mass to each rotor
    gravity: float = 9.81

    cable_length: float = 0.43         # length of the cable connecting the drone to the box


@dataclass
class DroneBoxOCPConfig:
    """
    Discretization, cost, initial/target state and solver settings for the tracking OCP.
    """
    sampling_time: float = 0.05
    N_stages: int = 100           # control horizon length; T = N_stages * sampling_time = 5 s
    n_s: int = 2                 # Runge-Kutta stages per finite element
    N_finite_elements: int = 2   # N_FE finite elements per control stage

    # `nosnoc` homotopy solver settings
    homotopy_update_slope: float = 0.2
    N_homotopy: int = 12
    complementarity_tol: float = 1e-6
    print_level: int = 3

    # Simulation settings
    N_FE_sim: int = 2

    max_thrust: float = 15.0     # each rotor thrust is constrained to [0, max_thrust]

    # Contacts (drone-ground, box-ground, cable) are modeled as perfectly inelastic (e = 0)
    restitution: float = 0.0

    # Running, terminal and control-effort cost weights.
    Q: np.ndarray = field(default_factory=lambda: np.diag([10.0, 10.0, 1.0, 100.0, 100.0]))
    Q_terminal: np.ndarray = field(default_factory=lambda: np.diag([10.0, 10.0, 10.0, 400.0, 400.0]))
    R: np.ndarray = field(default_factory=lambda: np.diag([0.05, 0.05]))

    x_init: np.ndarray = field(default_factory=lambda: np.array([-3.0, 0.0, 0.0, -2.7, 0.0]))
    v_init: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
    u_init: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))

    x_final: np.ndarray = field(default_factory=lambda: np.array([3.0, 3.0, 0.0, 3.0, 2.57]))
    v_final: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 0.0, 0.0]))


# ------------------------------------------------------------------ initial guess / reference

def build_reference_trajectory(cfg: DroneBoxConfig, ocp_cfg: DroneBoxOCPConfig, N):
    """
    Cosine-eased linear interpolation of the configuration from ``x_init`` to ``x_final``.

    Used for plotting / optional warm-start; the OCP cost itself tracks the terminal target.
    """
    x_ref = np.zeros((N + 1, cfg.nx))
    start = np.asarray(ocp_cfg.x_init, dtype=float).reshape(-1)
    end = np.asarray(ocp_cfg.x_final, dtype=float).reshape(-1)

    def ease(s):
        return (1.0 - np.cos(np.pi * np.clip(s, 0.0, 1.0))) / 2.0

    for k in range(N + 1):
        s = ease(k / N) if N > 0 else 0.0
        x_ref[k, :] = (1.0 - s) * start + s * end

    x_ref[0, :] = start
    x_ref[-1, :] = end
    return x_ref


# ------------------------------------------------------------------ model

def build_drone_box_model(cfg: DroneBoxConfig, ocp_cfg: DroneBoxOCPConfig):
    """
    Build the planar drone-towing-a-box problem as a `nosnoc.model.Cls`.

    Physics:
        state   x = (q, v), q = (p_x, p_z, pitch, b_x, b_z),
                            v = (v_x, v_z, v_pitch, v_bx, v_bz)   [n_q = n_v = 5]
        control u = (f_left, f_right)                             [rotor thrusts >= 0]

        M(q) v_dot = f_v(q, v, u) + J_normal(q) @ lambda_normal

    with M = diag(mass_d, mass_d, inertia, mass_b, mass_b) constant, and three unilateral
    contacts stacked in `f_c = (f_c_ground_drone, f_c_ground_box, f_c_cable)`:

      * f_c_ground_drone(q) = p_z >= 0, f_c_ground_box(q) = b_z >= 0
      * f_c_cable(q) = cable_length - ||(p_x,p_z) - (b_x,b_z)|| >= 0
    """
    nx, nu = cfg.nx, cfg.nu

    q = ca.SX.sym("q", nx)   # (p_x, p_z, pitch, b_x, b_z)
    v = ca.SX.sym("v", nx)   # (v_x, v_z, v_pitch, v_bx, v_bz)
    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)   # (f_left, f_right)

    pitch = q[2]
    f_left, f_right = u[0], u[1]

    M = np.diag([cfg.mass_d, cfg.mass_d, cfg.inertia, cfg.mass_b, cfg.mass_b])

    Fx_thrust = -(f_left + f_right) * ca.sin(pitch)
    Fz_thrust = (f_left + f_right) * ca.cos(pitch)
    torque_thrust = (f_right - f_left) * cfg.d

    f_v = ca.vertcat(
        Fx_thrust,
        Fz_thrust - cfg.mass_d * cfg.gravity,
        torque_thrust,
        0.0,
        -cfg.mass_b * cfg.gravity,
    )

    f_c_ground_drone = q[1]  # p_z >= 0
    f_c_ground_box = q[4]    # b_z >= 0

    diff = q[0:2] - q[3:5]
    dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)  # regularized distance
    f_c_cable = cfg.cable_length - dist

    f_c = ca.vertcat(f_c_ground_drone, f_c_ground_box, f_c_cable)  # n_c = 3

    q_final = ca.DM(ocp_cfg.x_final)
    v_final = ca.DM(ocp_cfg.v_final)

    u_hover = 0.5 * cfg.mass_d * cfg.gravity * ca.DM.ones(nu)
    f_q = (q - q_final).T @ ocp_cfg.Q @ (q - q_final) + (u - u_hover).T @ ocp_cfg.R @ (u - u_hover)

    f_q_T = (q - q_final).T @ ocp_cfg.Q_terminal @ (q - q_final) \
        + (v - v_final).T @ ocp_cfg.Q_terminal @ (v - v_final)

    lbu = np.full(nu, 0.0)
    ubu = np.full(nu, ocp_cfg.max_thrust)
    x0 = np.concatenate([ocp_cfg.x_init, ocp_cfg.v_init])

    model = nosnoc.model.Cls(
        x=x,
        u=u, lbu=lbu, ubu=ubu, u0=ocp_cfg.u_init,
        x0=x0,
        M=M,
        f_v=f_v,
        f_c=f_c,
        e=ocp_cfg.restitution,
        mu=0.0,
        f_q=f_q,
        f_q_T=f_q_T,
        name="drone_box",
    )
    return model


def build_drone_box_model_sim(cfg: DroneBoxConfig, ocp_cfg: DroneBoxOCPConfig):
    """
    Simulation twin of `build_drone_box_model` (same contacts / dynamics, no running cost).
    """
    nx, nu = cfg.nx, cfg.nu

    q = ca.SX.sym("q", nx)
    v = ca.SX.sym("v", nx)
    x = ca.vertcat(q, v)
    u = ca.SX.sym("u", nu)

    pitch = q[2]
    f_left, f_right = u[0], u[1]

    M = np.diag([cfg.mass_d, cfg.mass_d, cfg.inertia, cfg.mass_b, cfg.mass_b])

    Fx_thrust = -(f_left + f_right) * ca.sin(pitch)
    Fz_thrust = (f_left + f_right) * ca.cos(pitch)
    torque_thrust = (f_right - f_left) * cfg.d

    f_v = ca.vertcat(
        Fx_thrust,
        Fz_thrust - cfg.mass_d * cfg.gravity,
        torque_thrust,
        0.0,
        -cfg.mass_b * cfg.gravity,
    )

    f_c_ground_drone = q[1]
    f_c_ground_box = q[4]

    diff = q[0:2] - q[3:5]
    dist = ca.sqrt(ca.dot(diff, diff) + 1e-12)
    f_c_cable = cfg.cable_length - dist

    f_c = ca.vertcat(f_c_ground_drone, f_c_ground_box, f_c_cable)

    lbu = np.full(nu, 0.0)
    ubu = np.full(nu, ocp_cfg.max_thrust)
    x0 = np.concatenate([ocp_cfg.x_init, ocp_cfg.v_init])

    model = nosnoc.model.Cls(
        x=x,
        u=u, lbu=lbu, ubu=ubu, u0=ocp_cfg.u_init,
        x0=x0,
        M=M,
        f_v=f_v,
        f_c=f_c,
        e=ocp_cfg.restitution,
        mu=0.0,
        name="drone_box_sim",
    )
    return model
