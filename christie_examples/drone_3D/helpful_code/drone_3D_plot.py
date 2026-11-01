"""
Matplotlib plotting helpers for the 3D free-flyer drone OCP.

Figures:
  1. XYZ path (3D) with start / target markers
  2. Position & quaternion vs time
  3. Rotor thrusts (4) vs time
  4. Ground contact: gap p_z vs lambda_normal
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def _lambda_time_grid(solver):
    """
    Time of every RK stage point, matching ``solver.get_full('lambda_normal')``.
    """
    opts = solver.opts
    h = solver._fe_lengths()
    c = solver.dtp.rk.colloc_points()
    t, t_start = [], 0.0
    for jj in range(len(h)):
        for kk in range(opts.n_s):
            t.append(t_start + c[kk] * h[jj])
        t_start += h[jj]
    return np.array(t)


def plot_xyz_path(x_res, q_final=None, save_path=None):
    """3D spatial path of the drone (and box, if present in ``x_res``)."""
    x_res = np.asarray(x_res, dtype=float)
    px, py, pz = x_res[:, 0], x_res[:, 1], x_res[:, 2]
    has_box = x_res.shape[1] >= 10

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(px, py, pz, "-", color="tab:blue", linewidth=2, label="Drone path")
    ax.scatter(px[0], py[0], pz[0], color="black", s=40, label="Drone start", zorder=5)
    if has_box:
        bx, by, bz = x_res[:, 7], x_res[:, 8], x_res[:, 9]
        ax.plot(bx, by, bz, "-", color="tab:orange", linewidth=2, label="Box path")
        ax.scatter(bx[0], by[0], bz[0], color="saddlebrown", s=40, label="Box start", zorder=5)
    if q_final is not None:
        q_final = np.asarray(q_final, dtype=float).reshape(-1)
        ax.scatter(
            q_final[0], q_final[1], q_final[2],
            color="tab:green", marker="*", s=120, label="Drone tgt", zorder=5,
        )
        if has_box and q_final.size >= 10:
            ax.scatter(
                q_final[7], q_final[8], q_final[9],
                color="darkorange", marker="*", s=120, label="Box tgt", zorder=5,
            )
    # Ground plane hint at z = 0
    xs = np.concatenate([px, x_res[:, 7]]) if has_box else px
    ys = np.concatenate([py, x_res[:, 8]]) if has_box else py
    x_span = np.linspace(xs.min() - 0.2, xs.max() + 0.2, 2)
    y_span = np.linspace(ys.min() - 0.2, ys.max() + 0.2, 2)
    Xg, Yg = np.meshgrid(x_span, y_span)
    ax.plot_surface(Xg, Yg, np.zeros_like(Xg), alpha=0.15, color="saddlebrown")

    ax.set_xlabel("$p_x$ [m]")
    ax.set_ylabel("$p_y$ [m]")
    ax.set_zlabel("$p_z$ [m]")
    ax.set_title("3D drone + box path")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_state_timeseries(t, x_res, q_final=None, save_path=None):
    """Position and quaternion components vs time."""
    t = np.asarray(t, dtype=float)
    x_res = np.asarray(x_res, dtype=float)
    q_final = None if q_final is None else np.asarray(q_final, dtype=float).reshape(-1)

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    labels_pos = [r"$p_x$", r"$p_y$", r"$p_z$"]
    for i, lab in enumerate(labels_pos):
        axes[0].plot(t, x_res[:, i], label=lab)
        if q_final is not None:
            axes[0].axhline(q_final[i], color=f"C{i}", linestyle=":", alpha=0.6)
    axes[0].set_ylabel("Position [m]")
    axes[0].set_title("Position vs time")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.3)

    labels_quat = [r"$q_x$", r"$q_y$", r"$q_z$", r"$q_w$"]
    for i, lab in enumerate(labels_quat):
        axes[1].plot(t, x_res[:, 3 + i], label=lab)
    quat_norm = np.linalg.norm(x_res[:, 3:7], axis=1)
    axes[1].plot(t, quat_norm, "k--", alpha=0.5, label=r"$\|q\|$")
    axes[1].axhline(1.0, color="gray", linewidth=0.8)
    axes[1].set_xlabel("$t$ [s]")
    axes[1].set_ylabel("Quaternion")
    axes[1].set_title("Orientation vs time")
    axes[1].legend(loc="best", fontsize=8, ncol=3)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_thrusts(u_res, t_control, max_thrust: float, save_path=None):
    u_res = np.asarray(u_res, dtype=float)
    t_control = np.asarray(t_control, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4))
    for i in range(u_res.shape[1]):
        ax.step(
            t_control[:-1], u_res[:, i], where="post",
            label=f"$f_{i}$",
        )
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.axhline(max_thrust, color="r", linestyle=":", label="Thrust bound")
    ax.set_xlabel("$t$ [s]")
    ax.set_ylabel("Rotor thrust [N]")
    ax.set_title("Rotor thrust commands")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_contacts(t_full, x_full, t_lambda, lambda_normal, cable_length: float = 0.43,
                  save_path=None):
    """Contacts: drone-ground, box-ground, cable (falls back to drone-ground only)."""
    t_full = np.asarray(t_full, dtype=float)
    x_full = np.asarray(x_full, dtype=float)
    t_lambda = np.asarray(t_lambda, dtype=float)
    lambda_normal = np.asarray(lambda_normal, dtype=float)

    n_c = lambda_normal.shape[1] if np.ndim(lambda_normal) > 1 else 1
    if n_c >= 3 and x_full.shape[1] >= 10:
        ground_drone_gap = x_full[:, 2]
        ground_box_gap = x_full[:, 9]
        diff = x_full[:, 0:3] - x_full[:, 7:10]
        cable_gap = cable_length - np.linalg.norm(diff, axis=1)
        panels = [
            ("Drone-ground", ground_drone_gap, lambda_normal[:, 0], "tab:brown", "tab:red"),
            ("Box-ground", ground_box_gap, lambda_normal[:, 1], "tab:olive", "tab:red"),
            ("Cable", cable_gap, lambda_normal[:, 2], "tab:gray", "tab:purple"),
        ]
        fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)
        for ax, (title, gap, lam, gap_color, lam_color) in zip(axes, panels):
            ax.plot(t_full, gap, color=gap_color, label="Gap")
            ax_r = ax.twinx()
            ax_r.plot(t_lambda, lam, ".", color=lam_color, markersize=3, label="Contact force")
            ax.set_ylabel("Gap [m]", color=gap_color)
            ax_r.set_ylabel("Contact force [N]", color=lam_color)
            ax.set_title(f"{title}: gap vs. contact force")
            ax.axhline(0.0, color="k", linewidth=0.5)
            lines, labels = ax.get_legend_handles_labels()
            lines_r, labels_r = ax_r.get_legend_handles_labels()
            ax.legend(lines + lines_r, labels + labels_r, loc="upper right", fontsize=8)
            ax.grid(alpha=0.3)
        axes[-1].set_xlabel("$t$ [s]")
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
            print(f"Saved {save_path}")
        return fig

    ground_gap = x_full[:, 2]
    lam = lambda_normal[:, 0] if np.ndim(lambda_normal) > 1 else lambda_normal
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_full, ground_gap, color="tab:brown", label=r"Ground gap $p_z$")
    ax_r = ax.twinx()
    ax_r.plot(t_lambda, lam, ".", color="tab:red", markersize=3,
              label=r"$\lambda_{\mathrm{ground}}$")
    ax.set_xlabel("$t$ [s]")
    ax.set_ylabel("Gap [m]", color="tab:brown")
    ax_r.set_ylabel("Contact force [N]", color="tab:red")
    ax.set_title("Ground contact: gap vs. contact force")
    ax.axhline(0.0, color="k", linewidth=0.5)
    lines, labels = ax.get_legend_handles_labels()
    lines_r, labels_r = ax_r.get_legend_handles_labels()
    ax.legend(lines + lines_r, labels + labels_r, loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig
