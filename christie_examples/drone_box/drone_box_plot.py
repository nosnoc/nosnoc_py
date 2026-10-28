"""
Plotting helpers for the drone-towing-a-box-through-a-gap OCP result.

Figures:
  1. XZ path: drone + box trajectories, obstacles (inscribed ellipses), ground, starts,
     box target, and cable samples. Optional initial-guess dashed paths (not a tracking
     reference the OCP must follow end-to-end).
  2. Rotor thrusts over time.
  3. Contact diagnostics: drone-ground, box-ground, cable (gaps vs lambda_normal).
  4. Obstacle clearance (four g_path values over time).
  5. Flight GIF: drone + box + cable between them.
  6. Side-by-side XZ paths: OCP vs open-loop simulation.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from drone_box_model import (
    DroneBoxConfig,
    ellipse_params_bottom,
    ellipse_params_top,
    _outside_ellipse_expr,
)


def _drone_body_xz(px, pz, pitch, d):
    """World (p_x, p_z) of left/right rotor tips for a planar drone of half-span ``d``."""
    c, s = np.cos(pitch), np.sin(pitch)
    left = np.array([px - d * c, pz - d * s])
    right = np.array([px + d * c, pz + d * s])
    return left, right


def _draw_obstacles(ax, cfg: DroneBoxConfig):
    theta = np.linspace(0, 2 * np.pi, 200)
    for params, label in (
        (ellipse_params_bottom(cfg), "Bottom obstacle"),
        (ellipse_params_top(cfg), "Top obstacle"),
    ):
        cx, cz, a, b = params
        ax.fill(
            cx + a * np.cos(theta), cz + b * np.sin(theta),
            color="lightcoral", alpha=0.5, label=label,
        )


def _lambda_time_grid(solver):
    """
    Time of every RK stage point, in the same flattened (stage, finite-element, RK-stage) order
    as `solver.get_full('lambda_normal')` / `solver.get_full('y_gap')`.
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


def _draw_xz_scene(ax, x_res, x_ref_full, cfg: DroneBoxConfig, x_final=None,
                   show_guess=True, path_label_prefix=""):
    """Shared XZ drawing: obstacles, drone/box paths, cable samples, markers."""
    x_res = np.asarray(x_res, dtype=float)
    x_ref_full = np.asarray(x_ref_full, dtype=float) if x_ref_full is not None else None

    _draw_obstacles(ax, cfg)

    if show_guess and x_ref_full is not None:
        ax.plot(x_ref_full[:, 0], x_ref_full[:, 1], "--", color="tab:blue", alpha=0.45,
                label="Drone guess")
        ax.plot(x_ref_full[:, 3], x_ref_full[:, 4], "--", color="tab:orange", alpha=0.45,
                label="Box guess")

    drone_lab = f"{path_label_prefix}Drone path" if path_label_prefix else "Drone path"
    box_lab = f"{path_label_prefix}Box path" if path_label_prefix else "Box path"
    ax.plot(x_res[:, 0], x_res[:, 1], "-", color="tab:blue", linewidth=2, label=drone_lab)
    ax.plot(x_res[:, 3], x_res[:, 4], "-", color="tab:orange", linewidth=2, label=box_lab)

    n_show = 12
    idx = np.linspace(0, x_res.shape[0] - 1, n_show).astype(int)
    for i, k in enumerate(idx):
        ax.plot(
            [x_res[k, 0], x_res[k, 3]], [x_res[k, 1], x_res[k, 4]],
            "-", color="gray", linewidth=0.8, alpha=0.6,
            label="Cable" if i == 0 else None,
        )

    ax.plot(x_res[0, 0], x_res[0, 1], "o", color="tab:blue", zorder=5, label="Drone start")
    ax.plot(x_res[0, 3], x_res[0, 4], "o", color="tab:orange", zorder=5, label="Box start")
    if x_final is not None:
        x_final = np.asarray(x_final, dtype=float).reshape(-1)
        ax.plot(x_final[3], x_final[4], "*", color="tab:green", markersize=15,
                zorder=5, label="Box target")

    ax.axhline(0.0, color="saddlebrown", linewidth=2, label="Ground")


def plot_xz_path(x_res, x_ref_full, cfg: DroneBoxConfig, x_final=None, save_path=None):
    """
    Spatial plot of flown drone + box paths.

    ``x_ref_full`` is the kinematic initial guess (dashed), not a strict tracking reference.
    Pass ``x_final=ocp_cfg.x_final`` to mark the box target.
    """
    x_res = np.asarray(x_res, dtype=float)
    x_ref_full = np.asarray(x_ref_full, dtype=float)

    fig, ax = plt.subplots(figsize=(9, 6))
    _draw_xz_scene(ax, x_res, x_ref_full, cfg, x_final=x_final, show_guess=True)

    xs = np.concatenate([x_res[:, 0], x_res[:, 3], x_ref_full[:, 0], x_ref_full[:, 3]])
    zs = np.concatenate([x_res[:, 1], x_res[:, 4], x_ref_full[:, 1], x_ref_full[:, 4]])
    pad = 0.4
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(-0.2, max(zs.max(), cfg.z_max_b2) + pad)
    ax.set_xlabel("$p_x$ [m]")
    ax.set_ylabel("$p_z$ [m]")
    ax.set_title("Drone towing a box through a gap")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_xz_path_compare(x_ocp, x_sim, x_ref_full, cfg: DroneBoxConfig,
                         x_final=None, sim_label="Simulated", save_path=None):
    """Side-by-side XZ paths: OCP (left) vs open-loop simulation (right)."""
    x_ocp = np.asarray(x_ocp, dtype=float)
    x_sim = np.asarray(x_sim, dtype=float)
    x_ref_full = np.asarray(x_ref_full, dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
    panels = (
        (axes[0], x_ocp, "OCP"),
        (axes[1], x_sim, sim_label),
    )
    for ax, x_traj, title in panels:
        _draw_xz_scene(ax, x_traj, x_ref_full, cfg, x_final=x_final, show_guess=True)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("$p_x$ [m]")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=6, ncol=2)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("$p_z$ [m]")
    xs = np.concatenate([
        x_ocp[:, 0], x_ocp[:, 3], x_sim[:, 0], x_sim[:, 3],
        x_ref_full[:, 0], x_ref_full[:, 3],
    ])
    zs = np.concatenate([
        x_ocp[:, 1], x_ocp[:, 4], x_sim[:, 1], x_sim[:, 4],
        x_ref_full[:, 1], x_ref_full[:, 4],
    ])
    pad = 0.4
    for ax in axes:
        ax.set_xlim(xs.min() - pad, xs.max() + pad)
        ax.set_ylim(-0.2, max(zs.max(), cfg.z_max_b2) + pad)

    fig.suptitle("OCP vs simulation — drone & box paths", fontsize=12)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_thrusts(u_res, t_control, max_thrust: float, save_path=None):
    u_res = np.asarray(u_res, dtype=float)
    t_control = np.asarray(t_control, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.step(t_control[:-1], u_res[:, 0], where="post", label="$f_{\\mathrm{left}}$")
    ax.step(t_control[:-1], u_res[:, 1], where="post", label="$f_{\\mathrm{right}}$")
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.axhline(max_thrust, color="r", linestyle=":", label="Thrust bound")
    ax.set_xlabel("$t$ [s]")
    ax.set_ylabel("Rotor thrust [N]")
    ax.set_title("Rotor thrust commands")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_contacts(t_full, x_full, t_lambda, lambda_normal, cfg: DroneBoxConfig = None,
                  save_path=None):
    """Three contacts: drone-ground, box-ground, cable."""
    t_full = np.asarray(t_full, dtype=float)
    x_full = np.asarray(x_full, dtype=float)
    t_lambda = np.asarray(t_lambda, dtype=float)
    lambda_normal = np.asarray(lambda_normal, dtype=float)
    cfg = cfg or DroneBoxConfig()

    ground_drone_gap = x_full[:, 1]
    ground_box_gap = x_full[:, 4]
    diff = x_full[:, 0:2] - x_full[:, 3:5]
    cable_gap = cfg.cable_length - np.hypot(diff[:, 0], diff[:, 1])

    if np.ndim(lambda_normal) < 2 or lambda_normal.shape[1] < 3:
        raise ValueError(
            f"Expected lambda_normal with 3 columns [drone-ground, box-ground, cable], "
            f"got shape {lambda_normal.shape}."
        )

    panels = [
        ("Drone-ground contact", ground_drone_gap, lambda_normal[:, 0], "tab:brown", "tab:red"),
        ("Box-ground contact", ground_box_gap, lambda_normal[:, 1], "tab:olive", "tab:red"),
        ("Cable contact", cable_gap, lambda_normal[:, 2], "tab:gray", "tab:purple"),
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


def plot_obstacle_clearance(t_full, x_full, cfg: DroneBoxConfig, save_path=None):
    t_full = np.asarray(t_full, dtype=float)
    x_full = np.asarray(x_full, dtype=float)

    cx_b, cz_b, a_b, b_b = ellipse_params_bottom(cfg)
    cx_t, cz_t, a_t, b_t = ellipse_params_top(cfg)

    clearances = {
        "Drone vs. bottom obstacle": _outside_ellipse_expr(
            x_full[:, 0], x_full[:, 1], cx_b, cz_b, a_b, b_b),
        "Box vs. bottom obstacle": _outside_ellipse_expr(
            x_full[:, 3], x_full[:, 4], cx_b, cz_b, a_b, b_b),
        "Drone vs. top obstacle": _outside_ellipse_expr(
            x_full[:, 0], x_full[:, 1], cx_t, cz_t, a_t, b_t),
        "Box vs. top obstacle": _outside_ellipse_expr(
            x_full[:, 3], x_full[:, 4], cx_t, cz_t, a_t, b_t),
    }

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, clearance in clearances.items():
        ax.plot(t_full, np.asarray(clearance).flatten(), label=label)
    ax.axhline(0.0, color="k", linewidth=1.0, label=r"Obstacle boundary (must stay $\geq 0$)")
    ax.set_xlabel("$t$ [s]")
    ax.set_ylabel("Ellipse clearance (dimensionless)")
    ax.set_title("Obstacle-avoidance path constraints")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def animate_flight(x_res, t, x_ref_full, cfg: DroneBoxConfig, x_final=None,
                   save_path=None, fps=20, show=False):
    """
    Animate drone + box with the cable drawn between them.

    ``x_ref_full`` is unused for drawing the moving bodies (kept for API symmetry with
    the other examples); obstacles and the box target are shown as static overlays.
    """
    x_res = np.asarray(x_res, dtype=float)
    t = np.asarray(t, dtype=float)
    n_frames = x_res.shape[0]
    if n_frames < 2:
        raise ValueError("Need at least two states to animate.")

    px, pz, pitch = x_res[:, 0], x_res[:, 1], x_res[:, 2]
    bx, bz = x_res[:, 3], x_res[:, 4]
    d = float(cfg.d)
    box_half = 0.08

    xs = np.concatenate([px, bx])
    zs = np.concatenate([pz, bz])
    pad = max(0.4, 2.0 * d)

    fig, ax = plt.subplots(figsize=(9, 5))
    _draw_obstacles(ax, cfg)
    ax.axhline(0.0, color="saddlebrown", linewidth=2, label="Ground")
    if x_final is not None:
        x_final = np.asarray(x_final, dtype=float).reshape(-1)
        ax.plot(x_final[3], x_final[4], "*", color="tab:green", markersize=12,
                zorder=5, label="Box target")

    (trail_d,) = ax.plot([], [], "-", color="tab:blue", alpha=0.35, lw=1.2, label="Drone trail")
    (trail_b,) = ax.plot([], [], "-", color="tab:orange", alpha=0.35, lw=1.2, label="Box trail")
    (cable,) = ax.plot([], [], "-", color="gray", lw=1.5, label="Cable")
    (body,) = ax.plot([], [], "-", color="tab:blue", lw=3, solid_capstyle="round")
    (rotors,) = ax.plot([], [], "o", color="tab:cyan", markersize=7, label="Rotors")
    (com,) = ax.plot([], [], "o", color="black", markersize=4, zorder=5)
    box_patch = Rectangle((-box_half, -box_half), 2 * box_half, 2 * box_half,
                          facecolor="tab:orange", edgecolor="k", zorder=4)
    ax.add_patch(box_patch)
    time_txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9)

    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(-0.2, max(zs.max(), cfg.z_max_b2) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$p_x$ [m]")
    ax.set_ylabel("$p_z$ [m]")
    ax.set_title("Drone towing box")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    def update(frame):
        left, right = _drone_body_xz(px[frame], pz[frame], pitch[frame], d)
        body.set_data([left[0], right[0]], [left[1], right[1]])
        rotors.set_data([left[0], right[0]], [left[1], right[1]])
        com.set_data([px[frame]], [pz[frame]])
        cable.set_data([px[frame], bx[frame]], [pz[frame], bz[frame]])
        box_patch.set_xy((bx[frame] - box_half, bz[frame] - box_half))
        trail_d.set_data(px[: frame + 1], pz[: frame + 1])
        trail_b.set_data(bx[: frame + 1], bz[: frame + 1])
        time_txt.set_text(f"$t$ = {t[frame]:.2f} s")
        return body, rotors, com, cable, box_patch, trail_d, trail_b, time_txt

    dt = float(np.median(np.diff(t))) if n_frames > 1 else 1.0 / fps
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000.0 * dt, blit=False)

    if save_path is not None:
        anim.save(save_path, writer=PillowWriter(fps=max(1, int(round(1.0 / dt)))))
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return anim
