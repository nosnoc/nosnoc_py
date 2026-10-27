"""
Plotting helpers for the tethered-drone OCP result.

Figures:
  1. XZ path: flown trajectory vs. reference, ground line, and cable reach circle.
  2. Rotor thrusts (f_left, f_right) over time, with thrust bounds marked.
  3. Contact diagnostics: ground and cable gaps vs. lambda_normal
     (complementarity 0 <= lambda_normal _|_ f_c(q) >= 0).
  4. Flight GIF: planar drone (body + rotors) flying the solved trajectory.
  5. Side-by-side XZ paths: OCP vs open-loop simulation (plus shared reference).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from drone_cable_model import DroneCableConfig


def _drone_body_xz(px, pz, pitch, d):
    """World (p_x, p_z) of left/right rotor tips for a planar drone of half-span ``d``."""
    c, s = np.cos(pitch), np.sin(pitch)
    left = np.array([px - d * c, pz - d * s])
    right = np.array([px + d * c, pz + d * s])
    return left, right


def _draw_cable_reach(ax, cfg: DroneCableConfig):
    """Dashed circle of radius ``cable_length`` centered at ``cable_origin``."""
    theta = np.linspace(0, 2 * np.pi, 200)
    cx, cy = cfg.cable_origin
    ax.plot(cx + cfg.cable_length * np.cos(theta), cy + cfg.cable_length * np.sin(theta),
            ":", color="gray", label="Cable reach")
    ax.plot(cx, cy, "s", color="gray", markersize=5, label="Cable anchor")


def _lambda_time_grid(solver):
    """
    Time of every RK stage point, in the same flattened (stage, finite-element, RK-stage) order
    as `solver.get_full('lambda_normal')` / `solver.get_full('y_gap')`. `lambda_normal` has no
    left/right boundary point (see `discrete_time_problem/cls.py::_create_variables`), so it needs
    its own time grid rather than `get_time_grid_full()` (which includes those boundary points).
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


def plot_xz_path(x_res, x_ref_full, cfg: DroneCableConfig, save_path=None):
    x_res = np.asarray(x_res, dtype=float)
    x_ref_full = np.asarray(x_ref_full, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(x_ref_full[:, 0], x_ref_full[:, 1], "--", color="tab:purple", label="Reference path")
    ax.plot(x_res[:, 0], x_res[:, 1], "-", color="tab:blue", linewidth=2, label="Flown path")
    ax.plot(x_res[0, 0], x_res[0, 1], "o", color="black", zorder=5, label="Start")

    ax.axhline(0.0, color="saddlebrown", linewidth=2, label="Ground")
    _draw_cable_reach(ax, cfg)

    x_span = np.concatenate([x_ref_full[:, 0], x_res[:, 0]])
    z_span = np.concatenate([x_ref_full[:, 1], x_res[:, 1]])
    cx, cy = cfg.cable_origin
    pad = 0.3
    ax.set_xlim(min(x_span.min(), cx - cfg.cable_length) - pad,
                max(x_span.max(), cx + cfg.cable_length) + pad)
    ax.set_ylim(-0.2, max(z_span.max(), cy + cfg.cable_length) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$p_x$ [m]")
    ax.set_ylabel("$p_z$ [m]")
    ax.set_title("Tethered-drone flight path: climb, ellipse loop, descend")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_xz_path_compare(x_ocp, x_sim, x_ref_full, cfg: DroneCableConfig,
                         sim_label="Simulated", save_path=None):
    """
    Side-by-side (p_x, p_z) paths: OCP (left) vs open-loop simulation (right),
    both against the same reference.
    """
    x_ocp = np.asarray(x_ocp, dtype=float)
    x_sim = np.asarray(x_sim, dtype=float)
    x_ref_full = np.asarray(x_ref_full, dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    panels = (
        (axes[0], x_ocp, "OCP", "tab:blue"),
        (axes[1], x_sim, sim_label, "tab:orange"),
    )
    for ax, x_traj, title, color in panels:
        ax.plot(x_ref_full[:, 0], x_ref_full[:, 1], "--", color="tab:purple",
                label="Reference")
        ax.plot(x_traj[:, 0], x_traj[:, 1], "-", color=color, linewidth=2, label=title)
        ax.plot(x_traj[0, 0], x_traj[0, 1], "o", color="black", zorder=5, label="Start")
        ax.axhline(0.0, color="saddlebrown", linewidth=2, label="Ground")
        _draw_cable_reach(ax, cfg)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("$p_x$ [m]")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("$p_z$ [m]")

    xs = np.concatenate([x_ref_full[:, 0], x_ocp[:, 0], x_sim[:, 0]])
    zs = np.concatenate([x_ref_full[:, 1], x_ocp[:, 1], x_sim[:, 1]])
    cx, cy = cfg.cable_origin
    pad = 0.3
    for ax in axes:
        ax.set_xlim(min(xs.min(), cx - cfg.cable_length) - pad,
                    max(xs.max(), cx + cfg.cable_length) + pad)
        ax.set_ylim(-0.2, max(zs.max(), cy + cfg.cable_length) + pad)

    fig.suptitle("OCP vs simulation — flight path", fontsize=12)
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


def plot_contacts(t_full, x_full, t_lambda, lambda_normal, cfg: DroneCableConfig = None,
                  save_path=None):
    """
    Ground and cable contact diagnostics.

    ``cfg`` is optional (defaults to ``DroneCableConfig()``) and is only needed to
    reconstruct the cable gap from positions.
    """
    t_full = np.asarray(t_full, dtype=float)
    x_full = np.asarray(x_full, dtype=float)
    t_lambda = np.asarray(t_lambda, dtype=float)
    lambda_normal = np.asarray(lambda_normal, dtype=float)
    cfg = cfg or DroneCableConfig()

    ground_gap = x_full[:, 1]
    diff = x_full[:, 0:2] - cfg.cable_origin
    cable_gap = cfg.cable_length - np.hypot(diff[:, 0], diff[:, 1])

    # columns: [ground, cable]
    if np.ndim(lambda_normal) > 1 and lambda_normal.shape[1] >= 2:
        lambda_ground = lambda_normal[:, 0]
        lambda_cable = lambda_normal[:, 1]
        n_c = 2
    else:
        lambda_ground = lambda_normal[:, 0] if np.ndim(lambda_normal) > 1 else lambda_normal
        lambda_cable = None
        n_c = 1

    if n_c == 2:
        fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=(7, 4))
        axes = [ax0]

    ax = axes[0]
    ax.plot(t_full, ground_gap, color="tab:brown", label="Ground gap $p_z$")
    ax_r = ax.twinx()
    ax_r.plot(t_lambda, lambda_ground, ".", color="tab:red", markersize=3,
              label=r"Ground force $\lambda_{\mathrm{ground}}$")
    ax.set_ylabel("Gap [m]", color="tab:brown")
    ax_r.set_ylabel("Contact force [N]", color="tab:red")
    ax.set_title("Ground contact: gap vs. contact force")
    ax.axhline(0.0, color="k", linewidth=0.5)
    lines, labels = ax.get_legend_handles_labels()
    lines_r, labels_r = ax_r.get_legend_handles_labels()
    ax.legend(lines + lines_r, labels + labels_r, loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    if n_c == 2:
        ax = axes[1]
        ax.plot(t_full, cable_gap, color="tab:gray", label="Cable gap (cable_length - dist)")
        ax_r = ax.twinx()
        ax_r.plot(t_lambda, lambda_cable, ".", color="tab:purple", markersize=3,
                  label=r"Cable tension $\lambda_{\mathrm{cable}}$")
        ax.set_xlabel("$t$ [s]")
        ax.set_ylabel("Gap [m]", color="tab:gray")
        ax_r.set_ylabel("Contact force [N]", color="tab:purple")
        ax.set_title("Cable contact: gap vs. contact force")
        ax.axhline(0.0, color="k", linewidth=0.5)
        lines, labels = ax.get_legend_handles_labels()
        lines_r, labels_r = ax_r.get_legend_handles_labels()
        ax.legend(lines + lines_r, labels + labels_r, loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    else:
        axes[0].set_xlabel("$t$ [s]")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def animate_flight(x_res, t, x_ref_full, cfg: DroneCableConfig, save_path=None,
                   fps=20, show=False):
    """
    Animate the planar drone flying the solved trajectory in the (p_x, p_z) plane.

    The drone is drawn as a body bar between the two rotors, oriented by pitch.
    Saves a GIF when ``save_path`` is set (Pillow writer).
    """
    x_res = np.asarray(x_res, dtype=float)
    t = np.asarray(t, dtype=float)
    x_ref_full = np.asarray(x_ref_full, dtype=float)
    n_frames = x_res.shape[0]
    if n_frames < 2:
        raise ValueError("Need at least two states to animate.")

    px, pz, pitch = x_res[:, 0], x_res[:, 1], x_res[:, 2]
    d = float(cfg.d)

    x_span = np.concatenate([x_ref_full[:, 0], px])
    z_span = np.concatenate([x_ref_full[:, 1], pz])
    cx, cy = cfg.cable_origin
    pad = max(0.4, 2.0 * d)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x_ref_full[:, 0], x_ref_full[:, 1], "--", color="tab:purple",
            alpha=0.7, label="Reference")
    ax.axhline(0.0, color="saddlebrown", linewidth=2, label="Ground")
    _draw_cable_reach(ax, cfg)
    (trail,) = ax.plot([], [], "-", color="tab:blue", alpha=0.35, lw=1.5, label="Trail")
    (body,) = ax.plot([], [], "-", color="tab:blue", lw=3, solid_capstyle="round")
    (rotors,) = ax.plot([], [], "o", color="tab:orange", markersize=8, label="Rotors")
    (com,) = ax.plot([], [], "o", color="black", markersize=5, zorder=5)
    time_txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9)

    ax.set_xlim(min(x_span.min(), cx - cfg.cable_length) - pad,
                max(x_span.max(), cx + cfg.cable_length) + pad)
    ax.set_ylim(-0.2, max(z_span.max(), cy + cfg.cable_length) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$p_x$ [m]")
    ax.set_ylabel("$p_z$ [m]")
    ax.set_title("Drone flight")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    def update(frame):
        left, right = _drone_body_xz(px[frame], pz[frame], pitch[frame], d)
        body.set_data([left[0], right[0]], [left[1], right[1]])
        rotors.set_data([left[0], right[0]], [left[1], right[1]])
        com.set_data([px[frame]], [pz[frame]])
        trail.set_data(px[: frame + 1], pz[: frame + 1])
        time_txt.set_text(f"$t$ = {t[frame]:.2f} s")
        return body, rotors, com, trail, time_txt

    dt = float(np.median(np.diff(t))) if n_frames > 1 else 1.0 / fps
    interval_ms = 1000.0 * dt
    anim = FuncAnimation(fig, update, frames=n_frames, interval=interval_ms, blit=False)

    if save_path is not None:
        anim.save(save_path, writer=PillowWriter(fps=max(1, int(round(1.0 / dt)))))
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return anim
