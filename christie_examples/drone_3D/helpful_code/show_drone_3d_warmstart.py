"""
Inspect the OCP warm-start (no solve).

Builds the same ``x_guess`` / hover ``u`` used in ``drone_3D_ocp.solve_drone_3d_ocp``
and plots path, position, quaternion, body velocity, and thrusts.

Run (use your Pinocchio + nosnoc env)::

    conda activate pin312
    python helpful_code/show_drone_3d_warmstart.py
"""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np
import matplotlib.pyplot as plt

helpful_path = os.path.dirname(os.path.realpath(__file__))
drone_3d_path = os.path.dirname(helpful_path)
sys.path.append(drone_3d_path)
sys.path.append(helpful_path)
results_path = os.path.join(drone_3d_path, "results", "warmstart")
os.makedirs(results_path, exist_ok=True)

from drone_3D_model import Drone3DConfig, Drone3DOCPConfig
from drone_3D_ocp import build_straight_line_guess
import drone_3D_plot as plots


def build_warmstart(cfg: Drone3DConfig, ocp_cfg: Drone3DOCPConfig):
    """Return the exact warm-start arrays the OCP applies before ``solve()``."""
    N = int(ocp_cfg.N_stages)
    dt = float(ocp_cfg.sampling_time)
    T = N * dt

    x_guess = build_straight_line_guess(ocp_cfg, N, dt=dt, cfg=cfg)
    u_hover = (cfg.mass * cfg.gravity / cfg.nu) * np.ones(cfg.nu)
    # Control warm-start is constant hover on every stage (matches solve_drone_3d_ocp).
    u_guess = np.tile(np.asarray(u_hover, dtype=float).reshape(1, -1), (N, 1))

    t = np.linspace(0.0, T, N + 1)
    t_u = np.linspace(0.0, T, N + 1)  # edges for step plot (N intervals)
    return t, x_guess, t_u, u_guess, u_hover


def print_warmstart_summary(cfg, ocp_cfg, t, x_guess, u_guess, u_hover):
    nq = cfg.nq if hasattr(cfg, "nq") else cfg.nx
    q = x_guess[:, :nq]
    v = x_guess[:, nq:]
    cable_gap = cfg.cable_length - np.linalg.norm(q[:, 0:3] - q[:, 7:10], axis=1)
    print("=" * 70)
    print("3D DRONE+BOX OCP WARM-START (no solve)")
    print("=" * 70)
    print(f"Horizon:     T = {ocp_cfg.N_stages * ocp_cfg.sampling_time:.2f} s "
          f"({ocp_cfg.N_stages} stages x dt = {ocp_cfg.sampling_time} s)")
    print(f"N_FE / n_s:  {ocp_cfg.N_finite_elements} / {ocp_cfg.n_s}")
    print(f"cable L:     {cfg.cable_length:.3f} m")
    print("-" * 70)
    print(f"q_init:      {np.asarray(ocp_cfg.q_init)}")
    print(f"q_final:     {np.asarray(ocp_cfg.q_final)}")
    print(f"v_init:      {np.asarray(ocp_cfg.v_init)}")
    print(f"v_final:     {np.asarray(ocp_cfg.v_final)}")
    print(f"u warm-start (hover mg/4): {u_hover}  "
          f"(mg = {cfg.mass * cfg.gravity:.5f} N)")
    print("-" * 70)
    print(f"x_guess shape: {x_guess.shape}  (N+1, nq+nv) = "
          f"({ocp_cfg.N_stages + 1}, {nq + cfg.nv})")
    print(f"u_guess shape: {u_guess.shape}  (N, nu)")
    print(f"drone  start -> end: {q[0, 0:3]} -> {q[-1, 0:3]}")
    print(f"box    start -> end: {q[0, 7:10]} -> {q[-1, 7:10]}")
    print(f"quat   start -> end: {q[0, 3:7]} -> {q[-1, 3:7]}")
    print(f"cable gap range (L-dist, >=0 feasible): "
          f"[{cable_gap.min():.4f}, {cable_gap.max():.4f}] m")
    print(f"|v_lin| max: {np.linalg.norm(v[:, 0:3], axis=1).max():.4f} m/s")
    print(f"p_z range:   [{q[:, 2].min():.4f}, {q[:, 2].max():.4f}] m")
    print(f"b_z range:   [{q[:, 9].min():.4f}, {q[:, 9].max():.4f}] m")
    print("=" * 70)
    print("k    t[s]      px       py       pz      bx       by       bz     cable")
    for k in range(len(t)):
        print(
            f"{k:3d}  {t[k]:6.3f}  "
            f"{q[k, 0]:7.4f} {q[k, 1]:7.4f} {q[k, 2]:7.4f}  "
            f"{q[k, 7]:7.4f} {q[k, 8]:7.4f} {q[k, 9]:7.4f}  "
            f"{cable_gap[k]:7.4f}"
        )
    print("=" * 70)


def plot_velocity_timeseries(t, x_res, nq: int, save_path=None):
    """Body linear velocity and angular velocity vs time."""
    t = np.asarray(t, dtype=float)
    x_res = np.asarray(x_res, dtype=float)
    v = x_res[:, nq:]

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for i, lab in enumerate([r"$v_x$", r"$v_y$", r"$v_z$"]):
        axes[0].plot(t, v[:, i], label=lab)
    axes[0].set_ylabel("Body linear vel [m/s]")
    axes[0].set_title("Warm-start body linear velocity (FD of eased path)")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.3)

    for i, lab in enumerate([r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]):
        axes[1].plot(t, v[:, 3 + i], label=lab)
    axes[1].set_xlabel("$t$ [s]")
    axes[1].set_ylabel("Body angular vel [rad/s]")
    axes[1].set_title("Warm-start body angular velocity (held at 0)")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_path_projections(x_guess, q_final=None, save_path=None):
    """2D path projections for drone and box."""
    x_guess = np.asarray(x_guess, dtype=float)
    q_final = None if q_final is None else np.asarray(q_final, dtype=float).reshape(-1)
    has_box = x_guess.shape[1] >= 10

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    # (drone_i, drone_j, box_i, box_j, xlabel, ylabel)
    pairs = [
        (0, 1, 7, 8, r"$x$", r"$y$"),
        (0, 2, 7, 9, r"$x$", r"$z$"),
        (1, 2, 8, 9, r"$y$", r"$z$"),
    ]
    for ax, (i, j, bi, bj, xl, yl) in zip(axes, pairs):
        ax.plot(x_guess[:, i], x_guess[:, j], "-", color="tab:blue", linewidth=2, label="Drone")
        if has_box:
            ax.plot(x_guess[:, bi], x_guess[:, bj], "-", color="tab:orange", linewidth=2, label="Box")
        ax.scatter(x_guess[0, i], x_guess[0, j], color="black", s=40, zorder=5)
        if q_final is not None:
            ax.scatter(
                q_final[i], q_final[j], color="tab:green", marker="*", s=120, zorder=5,
                label="Drone tgt",
            )
            if has_box and q_final.size >= 10:
                ax.scatter(
                    q_final[bi], q_final[bj], color="darkorange", marker="*", s=120, zorder=5,
                    label="Box tgt",
                )
        ax.set_xlabel(f"{xl} [m]")
        ax.set_ylabel(f"{yl} [m]")
        ax.set_title(f"Warm-start {xl}-{yl}")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=7)
        ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def _safe_plot(label, fn):
    try:
        return fn()
    except Exception as exc:
        print(f"[warn] Skipping {label}: {exc}")
        traceback.print_exc()
        return None


def main():
    cfg = Drone3DConfig()
    ocp_cfg = Drone3DOCPConfig()

    t, x_guess, t_u, u_guess, u_hover = build_warmstart(cfg, ocp_cfg)
    print_warmstart_summary(cfg, ocp_cfg, t, x_guess, u_guess, u_hover)

    npz_path = os.path.join(results_path, "drone_warmstart.npz")
    np.savez(
        npz_path,
        t=t, x_guess=x_guess, t_u=t_u, u_guess=u_guess, u_hover=u_hover,
        q_init=np.asarray(ocp_cfg.q_init, dtype=float),
        q_final=np.asarray(ocp_cfg.q_final, dtype=float),
        v_init=np.asarray(ocp_cfg.v_init, dtype=float),
        v_final=np.asarray(ocp_cfg.v_final, dtype=float),
        sampling_time=ocp_cfg.sampling_time,
        N_stages=ocp_cfg.N_stages,
        N_FE=ocp_cfg.N_finite_elements,
        n_s=ocp_cfg.n_s,
        mass=cfg.mass,
        gravity=cfg.gravity,
        max_thrust=cfg.max_thrust,
    )
    print(f"Saved {npz_path}")

    # Always write 2D projections (more robust than mplot3d on some Windows setups).
    _safe_plot(
        "path projections",
        lambda: plot_path_projections(
            x_guess, q_final=ocp_cfg.q_final,
            save_path=os.path.join(results_path, "warmstart_path_2d.png"),
        ),
    )
    _safe_plot(
        "3D path",
        lambda: plots.plot_xyz_path(
            x_guess, q_final=ocp_cfg.q_final,
            save_path=os.path.join(results_path, "warmstart_xyz_path.png"),
        ),
    )
    _safe_plot(
        "state timeseries",
        lambda: plots.plot_state_timeseries(
            t, x_guess, q_final=ocp_cfg.q_final,
            save_path=os.path.join(results_path, "warmstart_state.png"),
        ),
    )
    _safe_plot(
        "velocity timeseries",
        lambda: plot_velocity_timeseries(
            t, x_guess, nq=cfg.nx,
            save_path=os.path.join(results_path, "warmstart_velocity.png"),
        ),
    )
    _safe_plot(
        "thrusts",
        lambda: plots.plot_thrusts(
            u_guess, t_u, cfg.max_thrust,
            save_path=os.path.join(results_path, "warmstart_thrusts.png"),
        ),
    )

    print(f"Figures written under {results_path}")
    if os.environ.get("MPLBACKEND", "").lower() != "agg":
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
