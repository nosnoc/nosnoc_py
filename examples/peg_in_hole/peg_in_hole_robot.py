from pathlib import Path

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon

import nosnoc
from nosnoc.model import GrowthDistancePair2D, stack_growth_distances

import peg_in_hole_2d_cls as cls
import peg_in_hole_pds as pds
from peg_in_hole_2d_cls import (get_solver_options, solve_homotopy, T, N_STAGES, TAU, PREPRINT_TAU_1, Q0, Q_REF, PEG,
                                ENVIRONMENT, ENV_NAMES, _world_vertices, _fe_end_states)
from peg_in_hole_impedance_cls import MASS, INERTIA, DAMPING, impedance_spring

MODEL = "cls"  # "pds" or "cls"
PREPRINT = True
N_FE = 2

BASE = np.array([4.5, 5.5])
LINKS = np.array([3.0, 3.0, 0.5])
PEG_HALF_HEIGHT = 1.0
OMEGA_MAX = 0.5

D_INV = np.linalg.inv(DAMPING)


def link_angles(theta):
    return [theta[0], theta[0] + theta[1], theta[0] + theta[1] + theta[2]]


def joint_positions(theta):
    """Base, elbow, wrist and gripper tip of the arm."""
    points = [BASE]
    for L, a in zip(LINKS, link_angles(theta)):
        points.append(points[-1] + L*np.array([np.cos(a), np.sin(a)]))
    return np.array(points)


def reference_pose(theta):
    """Pose of the peg rigidly attached to the gripper, the peg axis continues the last link."""
    a1, a2, a3 = link_angles(theta)
    x = BASE[0] + LINKS[0]*ca.cos(a1) + LINKS[1]*ca.cos(a2) + (LINKS[2] + PEG_HALF_HEIGHT)*ca.cos(a3)
    y = BASE[1] + LINKS[0]*ca.sin(a1) + LINKS[1]*ca.sin(a2) + (LINKS[2] + PEG_HALF_HEIGHT)*ca.sin(a3)
    return ca.vertcat(x, y, a3 + np.pi/2)


def inverse_kinematics(q):
    a3 = q[2] - np.pi/2
    wrist = q[:2] - (LINKS[2] + PEG_HALF_HEIGHT)*np.array([np.cos(a3), np.sin(a3)])
    d = wrist - BASE
    c2 = (d@d - LINKS[0]**2 - LINKS[1]**2)/(2*LINKS[0]*LINKS[1])
    best = None
    for theta2 in (np.arccos(c2), -np.arccos(c2)):
        theta1 = np.arctan2(d[1], d[0]) - np.arctan2(LINKS[1]*np.sin(theta2), LINKS[0] + LINKS[1]*np.cos(theta2))
        theta = np.array([theta1, theta2, a3 - theta1 - theta2])
        elbow_height = joint_positions(theta)[1, 1]
        if best is None or elbow_height > best[0]:
            best = (elbow_height, theta)
    return best[1]


THETA0 = inverse_kinematics(Q0)
WAYPOINTS = (Q0, np.array([Q_REF[0], 1.3, Q_REF[2]]), Q_REF)


def path_guess(t):
    """Peg pose guess: turn upright above the hole in the first half, then insert straight down."""
    s = np.clip(2*t/T, 0.0, 2.0)
    k = min(int(s), 1)
    return WAYPOINTS[k] + (s - k)*(WAYPOINTS[k+1] - WAYPOINTS[k])


def _joint_path(n=601):
    t = np.linspace(0, T, n)
    theta = np.unwrap(np.array([inverse_kinematics(path_guess(tk)) for tk in t]), axis=0)
    theta += 2*np.pi*np.round((THETA0 - theta[0])/(2*np.pi))
    return t, theta


def set_initial_guess(solver, gd, model, tau0):
    """Initialize states, algebraics and controls along the joint path of path_guess."""
    w = solver.dtp.w
    h = T/N_STAGES
    n_fe = solver.opts.N_finite_elements[0]
    colloc = solver.dtp.rk.colloc_points()
    t_path, theta_path = _joint_path()

    def theta_at(t):
        return np.array([np.interp(t, t_path, theta_path[:, k]) for k in range(3)])

    def time_of(key):
        ii, jj, kk = key
        if ii == 0:
            return 0.0
        c = 0.0 if kk == 0 else (colloc[kk-1] if kk <= len(colloc) else 1.0)
        return (ii - 1 + (jj - 1 + c)/n_fe)*h

    for key in w.x.ind_map:
        t = time_of(key)
        q = path_guess(t)
        if model == "cls":
            v = (path_guess(min(t + 1e-3, T)) - path_guess(max(t - 1e-3, 0.0)))/2e-3
            w.x[key](init=np.concatenate([q, v, theta_at(t)]))
        else:
            w.x[key](init=np.concatenate([q, theta_at(t)]))
    for key in w.z.ind_map:
        w.z[key](init=np.ravel(gd.initial_guess(path_guess(time_of(key)), tau0)))
    for (ii,) in w.u.ind_map:
        w.u[ii](init=np.clip((theta_at(ii*h) - theta_at((ii - 1)*h))/h, -OMEGA_MAX, OMEGA_MAX))


def _growth_distances(q_c, tau, relaxed_lp):
    return stack_growth_distances([
        GrowthDistancePair2D(PEG, q_c[:2], q_c[2], P_env, rho_env, 0.0, q_c, tau, name=f"gd{k}")
        for k, (P_env, rho_env) in enumerate(ENVIRONMENT)
    ], relaxed=relaxed_lp)


def peg_in_hole_model(model=MODEL, relaxed_lp=True, tau0=TAU):
    q_c = ca.SX.sym("q_c", 3)
    theta = ca.SX.sym("theta", 3)
    u = ca.SX.sym("u", 3)
    tau = ca.SX.sym("tau")

    gd = _growth_distances(q_c, tau, relaxed_lp)
    q_r = reference_pose(theta)
    v_r = ca.jacobian(q_r, theta)@u
    common = dict(
        u=u, lbu=-OMEGA_MAX*np.ones(3), ubu=OMEGA_MAX*np.ones(3),
        f_c=gd.f_c,
        z=gd.z, z0=gd.initial_guess(Q0, tau0), lbz=gd.lbz, ubz=gd.ubz,
        g_z=gd.g_z, lbg_z=gd.lbg_z, ubg_z=gd.ubg_z,
        p_global=tau, p_global_val=tau0,
        f_q=ca.sumsqr(u),
    )
    if model == "pds":
        return nosnoc.model.Pds(
            x=ca.vertcat(q_c, theta),
            x0=np.concatenate([Q0, THETA0]),
            f=ca.vertcat(v_r + D_INV@impedance_spring(q_r, q_c), u),
            J_n=ca.vertcat(D_INV@gd.J_normal, ca.SX.zeros(3, gd.f_c.size1())),
            f_q_T=1e4*ca.sumsqr(q_c - Q_REF) + 1e2*ca.sumsqr(q_r - Q_REF),
            **common,
        ), gd
    v_c = ca.SX.sym("v_c", 3)
    return nosnoc.model.Cls(
        x=ca.vertcat(q_c, v_c, theta),
        x0=np.concatenate([Q0, np.zeros(3), THETA0]),
        f_v=impedance_spring(q_r, q_c) + DAMPING@(v_r - v_c),
        f_w=u,
        e=0,
        J_normal=gd.J_normal,
        M=np.diag([MASS, MASS, INERTIA]),
        f_q_T=1e4*ca.sumsqr(ca.vertcat(q_c - Q_REF, v_c)) + 1e2*ca.sumsqr(q_r - Q_REF),
        **common,
    ), gd


def get_default_options(model=MODEL, **kwargs) -> nosnoc.Options:
    module = pds if model == "pds" else cls
    return module.get_default_options(**({"N_finite_elements": N_FE} | kwargs))


def solve_ocp(opts=None, model=MODEL, preprint=PREPRINT):
    if opts is None:
        opts = get_default_options(model)
    tau0 = PREPRINT_TAU_1 if preprint else TAU
    ocp_model, gd = peg_in_hole_model(model, relaxed_lp=not preprint, tau0=tau0)
    solver = nosnoc.OcpSolver(ocp_model, opts, get_solver_options())
    set_initial_guess(solver, gd, model, tau0)
    solve_homotopy(solver, preprint)
    return solver, gd


def _states(solver, model):
    if model == "cls":
        t, x = _fe_end_states(solver)
        return t, x[:, :3], x[:, 6:9]
    x = solver.get("x")
    return solver.get_time_grid(), x[:, :3], x[:, 3:6]


def plot_results(solver, gd, model=MODEL):
    t, q_c, theta = _states(solver, model)
    q_r = np.array([np.ravel(reference_pose(th)) for th in theta])
    t_stages = np.linspace(0, T, N_STAGES + 1)
    t_colloc = (t[:-1, None] + np.outer(np.diff(t), solver.dtp.rk.colloc_points())).ravel()
    u_res = np.reshape(solver.get("u"), (N_STAGES, -1))
    lambda_res = np.array(solver.get_full("lambda_normal"))
    f_c_fun = ca.Function("f_c", [gd.z], [gd.f_c])
    gap = np.array([np.ravel(f_c_fun(z)) for z in solver.get("z")])

    fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for k, label in enumerate([r"\rho_x", r"\rho_y", r"\theta"]):
        axs[0, 0].plot(t, q_c[:, k], color=f"C{k}", label=f"${label}$")
        axs[0, 0].plot(t, q_r[:, k], color=f"C{k}", ls=":")
        axs[0, 0].axhline(Q_REF[k], color=f"C{k}", ls="--", alpha=0.5)
        axs[0, 1].plot(t, theta[:, k], color=f"C{k}", label=fr"$\vartheta_{k+1}$")
        axs[0, 2].stairs(u_res[:, k], t_stages, color=f"C{k}", label=fr"$\dot\vartheta_{k+1}$")
    for k in range(lambda_res.shape[1]):
        axs[1, 0].plot(t_colloc, lambda_res[:, k], ".-", color=f"C{k}", label=ENV_NAMES[k])
        axs[1, 1].plot(t, gap[:, k], color=f"C{k}", label=ENV_NAMES[k])
    spring = np.linalg.norm(q_r[:, :2] - q_c[:, :2], axis=1)
    axs[1, 2].plot(t, spring, color="k", label=r"$\|\rho_r - \rho_c\|$")
    axs[1, 2].plot(t, np.abs(q_r[:, 2] - q_c[:, 2]), color="C3", label=r"$|\theta_r - \theta_c|$")
    axs[0, 0].set_title("peg pose (dotted: gripper reference, dashed: target)")
    axs[0, 1].set_title("joint angles")
    axs[0, 2].set_title(fr"joint velocities ($|\dot\vartheta_i| \leq {OMEGA_MAX}$)")
    axs[1, 0].set_title("contact forces")
    axs[1, 1].set_title("growth distances")
    axs[1, 2].set_title("wrist deflection")
    for ax in axs.flat:
        ax.grid()
        ax.legend(loc="upper right", fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("$t$")
    fig.suptitle(f"robot arm peg-in-hole, {model.upper()}")
    fig.tight_layout()
    return fig


def animate(solver, model=MODEL, gif_path=None):
    t, q_c, theta = _states(solver, model)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    ax.set_xlim(-2, 7)
    ax.set_ylim(-3, 6.5)
    ax.grid()
    for P, rho in ENVIRONMENT:
        ax.add_patch(Polygon(_world_vertices(P, rho, 0.0), color="gray"))
    ax.add_patch(Polygon(_world_vertices(PEG, Q_REF[:2], Q_REF[2]), fill=False, ls="--", color="C3"))
    ax.plot(*BASE, "ks", ms=12)
    reference = ax.add_patch(Polygon(_world_vertices(PEG, Q0[:2], Q0[2]), fill=False, ls=":", color="C1"))
    peg = ax.add_patch(Polygon(_world_vertices(PEG, Q0[:2], Q0[2]), color="C0", alpha=0.8))
    (arm,) = ax.plot([], [], "o-", color="k", lw=4, ms=7)
    (trail,) = ax.plot([], [], "-", color="C0", alpha=0.3)

    def update(k):
        q_r = np.ravel(reference_pose(theta[k]))
        arm.set_data(*joint_positions(theta[k]).T)
        reference.set_xy(_world_vertices(PEG, q_r[:2], q_r[2]))
        peg.set_xy(_world_vertices(PEG, q_c[k, :2], q_c[k, 2]))
        trail.set_data(q_c[:k+1, 0], q_c[:k+1, 1])
        return arm, reference, peg, trail

    anim = FuncAnimation(fig, update, frames=len(t), interval=1000*T/(len(t) - 1), blit=True)
    if gif_path is not None:
        anim.save(gif_path, writer="pillow", fps=(len(t) - 1)/T)
    return anim


def example(model=MODEL, plot=True):
    solver, gd = solve_ocp(model=model)
    _, q_c, _ = _states(solver, model)
    print(f"{model.upper()}: objective {np.asarray(solver.get_objective()).item():.4f}, "
          f"|q_T - q_ref| = {np.linalg.norm(q_c[-1] - Q_REF):.2e}")
    if plot:
        out = Path(__file__).parent
        plot_results(solver, gd, model).savefig(out / f"peg_in_hole_robot_{model}.png", dpi=150)
        anim = animate(solver, model, gif_path=out / f"peg_in_hole_robot_{model}.gif")
        plt.show()
    return solver


if __name__ == "__main__":
    example()
