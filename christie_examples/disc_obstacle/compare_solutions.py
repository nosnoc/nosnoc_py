"""
Compare two saved disc-obstacle OCP solutions (.npz).

Default paths (FESD on vs off from a typical experiment):
  results/ocp_solution_fesd_true.npz
  results/ocp_solution.npz

Usage:
  python compare_solutions.py
  python compare_solutions.py path/to/a.npz path/to/b.npz
  python compare_solutions.py a.npz b.npz --no-plot
  python compare_solutions.py --gif          # also write side-by-side GIF
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEFAULT_A = RESULTS / "ocp_solution_fesd_true.npz"
DEFAULT_B = RESULTS / "ocp_solution.npz"
DEFAULT_GIF = RESULTS / "compare_side_by_side.gif"


def _circle(radius, center):
    tt = np.linspace(0, 2 * np.pi, 100)
    return radius * np.cos(tt) + center[0], radius * np.sin(tt) + center[1]


def _label(path: Path, sol) -> str:
    name = path.stem
    if "use_fesd" in sol.files:
        return f"{name} (use_fesd={bool(sol['use_fesd'])})"
    return name


def _terminal_errors(sol) -> dict:
    """How far the final state is from the ideal reference ``X_REF``."""
    x_end = np.asarray(sol["x"][-1], dtype=float)
    x_ref = np.asarray(sol["X_REF"], dtype=float)
    dq = x_end[0:4] - x_ref[0:4]
    dv = x_end[4:8] - x_ref[4:8]
    return {
        "x_end": x_end,
        "x_ref": x_ref,
        "pos_error": float(np.linalg.norm(dq)),
        "vel_error": float(np.linalg.norm(dv)),
        "state_error": float(np.linalg.norm(x_end - x_ref)),
        "disc1_pos_error": float(np.linalg.norm(dq[0:2])),
        "disc2_pos_error": float(np.linalg.norm(dq[2:4])),
    }


def _gap_min(sol) -> float:
    """Min disc-disc gap f_c = ||q1-q2||^2 - (R1+R2)^2 (should be >= 0)."""
    x = sol["x"]
    r1, r2 = float(sol["R1"]), float(sol["R2"])
    d2 = np.sum((x[:, 0:2] - x[:, 2:4]) ** 2, axis=1)
    return float(np.min(d2 - (r1 + r2) ** 2))


def _obstacle_clearance_min(sol) -> float:
    """Min of ||qi||^2 - (R_ob+Ri)^2 for both discs (should be >= 0)."""
    x = sol["x"]
    q_ob = sol["Q_OB"]
    r_ob = float(sol["R_OB"])
    r1, r2 = float(sol["R1"]), float(sol["R2"])
    c1 = np.sum((x[:, 0:2] - q_ob) ** 2, axis=1) - (r_ob + r1) ** 2
    c2 = np.sum((x[:, 2:4] - q_ob) ** 2, axis=1) - (r_ob + r2) ** 2
    return float(min(np.min(c1), np.min(c2)))


def _interp_state(t_src, x_src, t_query):
    """Component-wise interpolate state trajectory onto t_query."""
    x_src = np.asarray(x_src, dtype=float)
    t_src = np.asarray(t_src, dtype=float)
    # Drop duplicate times (CLS pre/post impact) so interp is well-defined.
    keep = np.ones(t_src.shape, dtype=bool)
    keep[1:] &= np.diff(t_src) > 1e-14
    t_u, x_u = t_src[keep], x_src[keep]
    out = np.zeros((len(t_query), x_u.shape[1]))
    for j in range(x_u.shape[1]):
        out[:, j] = np.interp(t_query, t_u, x_u[:, j])
    return out


def _interp_control(t_u, u, t_query):
    """Piecewise-constant control: hold u[k] on [t_u[k], t_u[k+1])."""
    t_u = np.asarray(t_u, dtype=float)
    u = np.asarray(u, dtype=float)
    # np.interp needs samples at interval starts; append last value at T.
    t_ext = np.concatenate([t_u, [t_u[-1] + 1e-9]])
    u_ext = np.vstack([u, u[-1:]])
    out = np.zeros((len(t_query), u.shape[1]))
    for j in range(u.shape[1]):
        # right=True style: use searchsorted
        idx = np.searchsorted(t_u, t_query, side="right") - 1
        idx = np.clip(idx, 0, len(u) - 1)
        out[:, j] = u[idx, j]
    return out


def print_summary(path_a: Path, sol_a, path_b: Path, sol_b) -> None:
    la, lb = _label(path_a, sol_a), _label(path_b, sol_b)
    print("=" * 72)
    print("OCP SOLUTION COMPARISON")
    print("=" * 72)
    print(f"A: {path_a}")
    print(f"B: {path_b}")
    print("-" * 72)

    ea, eb = _terminal_errors(sol_a), _terminal_errors(sol_b)

    rows = [
        ("label", la, lb),
        ("converged", int(sol_a["converged"]) if "converged" in sol_a.files else "?",
         int(sol_b["converged"]) if "converged" in sol_b.files else "?"),
        ("objective", float(sol_a["objective"]), float(sol_b["objective"])),
        # Terminal error vs ideal X_REF = swapped poses, at rest.
        ("term ||q - q_ref||", ea["pos_error"], eb["pos_error"]),
        ("term ||v - v_ref||", ea["vel_error"], eb["vel_error"]),
        ("term ||x - x_ref||", ea["state_error"], eb["state_error"]),
        ("term disc1 pos err", ea["disc1_pos_error"], eb["disc1_pos_error"]),
        ("term disc2 pos err", ea["disc2_pos_error"], eb["disc2_pos_error"]),
        ("min disc-disc gap", _gap_min(sol_a), _gap_min(sol_b)),
        ("min obstacle clearance", _obstacle_clearance_min(sol_a), _obstacle_clearance_min(sol_b)),
        ("T", float(sol_a["T"]), float(sol_b["T"])),
        ("N_stages", int(sol_a["N_stages"]), int(sol_b["N_stages"])),
        ("N_FE", int(sol_a["N_FE"]), int(sol_b["N_FE"])),
        ("n_s", int(sol_a["n_s"]), int(sol_b["n_s"])),
        ("x shape", sol_a["x"].shape, sol_b["x"].shape),
        ("u shape", sol_a["u"].shape, sol_b["u"].shape),
        ("has h", "h" in sol_a.files, "h" in sol_b.files),
    ]
    if "wall_time_total" in sol_a.files or "wall_time_total" in sol_b.files:
        wa = float(sol_a["wall_time_total"]) if "wall_time_total" in sol_a.files else float("nan")
        wb = float(sol_b["wall_time_total"]) if "wall_time_total" in sol_b.files else float("nan")
        rows.append(("wall_time_total [s]", wa, wb))

    print(f"{'metric':<24} {'A':>20} {'B':>20} {'B - A':>14}")
    print("-" * 72)
    for name, a, b in rows:
        if isinstance(a, float) and isinstance(b, float):
            diff = b - a
            print(f"{name:<24} {a:>20.6g} {b:>20.6g} {diff:>14.6g}")
        else:
            print(f"{name:<24} {str(a):>20} {str(b):>20} {'':>14}")

    # Explicit final vs ideal states (easier to read than norms alone).
    print("-" * 72)
    print("Terminal state vs ideal X_REF (swapped positions, zero velocity):")
    print(f"  ideal q = {ea['x_ref'][0:4]}")
    print(f"  ideal v = {ea['x_ref'][4:8]}")
    print(f"  A final q = {ea['x_end'][0:4]}")
    print(f"  A final v = {ea['x_end'][4:8]}")
    print(f"  B final q = {eb['x_end'][0:4]}")
    print(f"  B final v = {eb['x_end'][4:8]}")
    print(f"  A: ||q-q_ref||={ea['pos_error']:.6g}, ||v-v_ref||={ea['vel_error']:.6g}, "
          f"||x-x_ref||={ea['state_error']:.6g}")
    print(f"  B: ||q-q_ref||={eb['pos_error']:.6g}, ||v-v_ref||={eb['vel_error']:.6g}, "
          f"||x-x_ref||={eb['state_error']:.6g}")
    print(f"  B-A: Δ||q||={eb['pos_error']-ea['pos_error']:.6g}, "
          f"Δ||v||={eb['vel_error']-ea['vel_error']:.6g}, "
          f"Δ||x||={eb['state_error']-ea['state_error']:.6g}")

    # Trajectory differences on a common time grid (from A).
    t_ref = np.linspace(0.0, min(float(sol_a["T"]), float(sol_b["T"])), 401)
    xa = _interp_state(sol_a["t"], sol_a["x"], t_ref)
    xb = _interp_state(sol_b["t"], sol_b["x"], t_ref)
    ua = _interp_control(sol_a["t_u"], sol_a["u"], t_ref)
    ub = _interp_control(sol_b["t_u"], sol_b["u"], t_ref)

    dx = xb - xa
    du = ub - ua
    print("-" * 72)
    print("Interpolated trajectory difference (B - A) on shared time grid:")
    print(f"  max |Δq| (positions)     {np.max(np.abs(dx[:, 0:4])):.4e}")
    print(f"  rms |Δq|                 {np.sqrt(np.mean(dx[:, 0:4]**2)):.4e}")
    print(f"  max |Δv| (velocities)    {np.max(np.abs(dx[:, 4:8])):.4e}")
    print(f"  rms |Δv|                 {np.sqrt(np.mean(dx[:, 4:8]**2)):.4e}")
    print(f"  max |Δu| (controls)      {np.max(np.abs(du)):.4e}")
    print(f"  rms |Δu|                 {np.sqrt(np.mean(du**2)):.4e}")
    print("=" * 72)


def animate_side_by_side(
    path_a: Path,
    sol_a,
    path_b: Path,
    sol_b,
    *,
    gif_path: Path | None = DEFAULT_GIF,
    n_frames: int = 80,
    show: bool = True,
):
    """
    Synced side-by-side animation: left = solution A, right = solution B.
    Writes a single GIF with both panels next to each other.
    """
    la, lb = _label(path_a, sol_a), _label(path_b, sol_b)
    T = min(float(sol_a["T"]), float(sol_b["T"]))
    t_ref = np.linspace(0.0, T, n_frames)
    xa = _interp_state(sol_a["t"], sol_a["x"], t_ref)
    xb = _interp_state(sol_b["t"], sol_b["x"], t_ref)

    r1 = float(sol_a["R1"])
    r2 = float(sol_a["R2"])
    r_ob = float(sol_a["R_OB"])
    q_ob = np.asarray(sol_a["Q_OB"], dtype=float)
    x_ref = np.asarray(sol_a["X_REF"], dtype=float)

    lim = max(np.max(np.abs(xa[:, 0:4])), np.max(np.abs(xb[:, 0:4]))) + 1.0

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    artists = []
    for ax, x, title in (
        (axes[0], xa, f"A: {la}"),
        (axes[1], xb, f"B: {lb}"),
    ):
        ax.set_aspect("equal")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("$x$ [m]")
        ax.set_ylabel("$y$ [m]")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
        ax.plot(*_circle(r_ob, q_ob), "k-", lw=1.5)
        ax.plot(*_circle(r1, x_ref[0:2]), color="C0", alpha=0.35)
        ax.plot(*_circle(r2, x_ref[2:4]), color="C3", alpha=0.35)
        (d1,) = ax.plot([], [], "-", color="C0", lw=2, label="disc 1")
        (d2,) = ax.plot([], [], "-", color="C3", lw=2, label="disc 2")
        (tr1,) = ax.plot([], [], "-", color="C0", alpha=0.35)
        (tr2,) = ax.plot([], [], "-", color="C3", alpha=0.35)
        time_txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9)
        ax.legend(loc="upper right", fontsize=8)
        artists.append((x, d1, d2, tr1, tr2, time_txt))

    def update(frame):
        outs = []
        for x, d1, d2, tr1, tr2, time_txt in artists:
            q1, q2 = x[frame, 0:2], x[frame, 2:4]
            d1.set_data(*_circle(r1, q1))
            d2.set_data(*_circle(r2, q2))
            tr1.set_data(x[: frame + 1, 0], x[: frame + 1, 1])
            tr2.set_data(x[: frame + 1, 2], x[: frame + 1, 3])
            time_txt.set_text(f"t = {t_ref[frame]:.2f} s")
            outs.extend([d1, d2, tr1, tr2, time_txt])
        return outs

    dt = T / max(n_frames - 1, 1)
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 * dt, blit=False)
    fig.tight_layout()

    if gif_path is not None:
        gif_path = Path(gif_path)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        fps = max(1, int(round(1.0 / dt)))
        anim.save(gif_path, writer=PillowWriter(fps=fps))
        print(f"Saved side-by-side GIF to {gif_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)
    return anim


def plot_comparison(path_a: Path, sol_a, path_b: Path, sol_b, save_dir: Path | None = None):
    la, lb = _label(path_a, sol_a), _label(path_b, sol_b)
    t_ref = np.linspace(0.0, min(float(sol_a["T"]), float(sol_b["T"])), 401)
    xa = _interp_state(sol_a["t"], sol_a["x"], t_ref)
    xb = _interp_state(sol_b["t"], sol_b["x"], t_ref)
    ua = _interp_control(sol_a["t_u"], sol_a["u"], t_ref)
    ub = _interp_control(sol_b["t_u"], sol_b["u"], t_ref)

    # --- XY paths ---
    fig1, ax = plt.subplots(figsize=(7, 7))
    r_ob = float(sol_a["R_OB"])
    q_ob = sol_a["Q_OB"]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(q_ob[0] + r_ob * np.cos(th), q_ob[1] + r_ob * np.sin(th), "k-", lw=1.5, label="obstacle")
    ax.plot(xa[:, 0], xa[:, 1], "-", color="C0", label=f"disc1 A: {la}")
    ax.plot(xa[:, 2], xa[:, 3], "-", color="C3", label=f"disc2 A")
    ax.plot(xb[:, 0], xb[:, 1], "--", color="C0", label=f"disc1 B: {lb}")
    ax.plot(xb[:, 2], xb[:, 3], "--", color="C3", label=f"disc2 B")
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel("$y$ [m]")
    ax.set_title("XY paths")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig1.tight_layout()

    # --- states / controls vs time ---
    fig2, axs = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    axs[0].plot(t_ref, xa[:, 0], "-", color="C0", label="A $q_{1x}$")
    axs[0].plot(t_ref, xb[:, 0], "--", color="C0", label="B $q_{1x}$")
    axs[0].plot(t_ref, xa[:, 2], "-", color="C3", label="A $q_{2x}$")
    axs[0].plot(t_ref, xb[:, 2], "--", color="C3", label="B $q_{2x}$")
    axs[0].set_ylabel("$q_x$")
    axs[0].legend(fontsize=7, ncol=2)
    axs[0].grid(alpha=0.3)

    axs[1].plot(t_ref, xa[:, 1], "-", color="C0", label="A $q_{1y}$")
    axs[1].plot(t_ref, xb[:, 1], "--", color="C0", label="B $q_{1y}$")
    axs[1].plot(t_ref, xa[:, 3], "-", color="C3", label="A $q_{2y}$")
    axs[1].plot(t_ref, xb[:, 3], "--", color="C3", label="B $q_{2y}$")
    axs[1].set_ylabel("$q_y$")
    axs[1].legend(fontsize=7, ncol=2)
    axs[1].grid(alpha=0.3)

    axs[2].plot(t_ref, np.linalg.norm(xa[:, 4:6], axis=1), "-", color="C0", label="A $|v_1|$")
    axs[2].plot(t_ref, np.linalg.norm(xb[:, 4:6], axis=1), "--", color="C0", label="B $|v_1|$")
    axs[2].plot(t_ref, np.linalg.norm(xa[:, 6:8], axis=1), "-", color="C3", label="A $|v_2|$")
    axs[2].plot(t_ref, np.linalg.norm(xb[:, 6:8], axis=1), "--", color="C3", label="B $|v_2|$")
    axs[2].set_ylabel("$|v|$")
    axs[2].legend(fontsize=7, ncol=2)
    axs[2].grid(alpha=0.3)

    axs[3].plot(t_ref, ua[:, 0], "-", color="C0", label="A $u_x$")
    axs[3].plot(t_ref, ub[:, 0], "--", color="C0", label="B $u_x$")
    axs[3].plot(t_ref, ua[:, 1], "-", color="C1", label="A $u_y$")
    axs[3].plot(t_ref, ub[:, 1], "--", color="C1", label="B $u_y$")
    axs[3].set_ylabel("$u$")
    axs[3].set_xlabel("$t$ [s]")
    axs[3].legend(fontsize=7, ncol=2)
    axs[3].grid(alpha=0.3)
    fig2.suptitle("State / control comparison")
    fig2.tight_layout()

    # --- absolute differences ---
    fig3, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    axs[0].plot(t_ref, np.linalg.norm(dx := (xb[:, 0:4] - xa[:, 0:4]), axis=1))
    axs[0].set_ylabel(r"$|\Delta q|$")
    axs[0].set_title("Pointwise differences $|B - A|$")
    axs[0].grid(alpha=0.3)
    axs[1].plot(t_ref, np.linalg.norm(xb[:, 4:8] - xa[:, 4:8], axis=1))
    axs[1].set_ylabel(r"$|\Delta v|$")
    axs[1].grid(alpha=0.3)
    axs[2].plot(t_ref, np.linalg.norm(ub - ua, axis=1))
    axs[2].set_ylabel(r"$|\Delta u|$")
    axs[2].set_xlabel("$t$ [s]")
    axs[2].grid(alpha=0.3)
    fig3.tight_layout()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        fig1.savefig(save_dir / "compare_xy_paths.png", dpi=150)
        fig2.savefig(save_dir / "compare_time_series.png", dpi=150)
        fig3.savefig(save_dir / "compare_differences.png", dpi=150)
        print(f"Saved comparison figures under {save_dir}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Compare two disc-obstacle OCP .npz solutions.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Two .npz files (default: ocp_solution_fesd_true.npz and ocp_solution.npz)",
    )
    parser.add_argument("--no-plot", action="store_true", help="Print summary only (no figures/GIF)")
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Also write PNGs into results/",
    )
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Skip the side-by-side comparison GIF (default: write GIF).",
    )
    parser.add_argument(
        "--gif-path",
        type=Path,
        default=DEFAULT_GIF,
        help=f"Output GIF path (default: {DEFAULT_GIF})",
    )
    parser.add_argument(
        "--gif-frames",
        type=int,
        default=80,
        help="Number of animation frames (default: 80).",
    )
    args = parser.parse_args()

    if len(args.paths) == 0:
        path_a, path_b = DEFAULT_A, DEFAULT_B
    elif len(args.paths) == 2:
        path_a, path_b = args.paths
    else:
        parser.error("Pass zero or two .npz paths.")

    for p in (path_a, path_b):
        if not p.is_file():
            raise FileNotFoundError(f"Missing solution file: {p}")

    make_gif = (not args.no_gif) and (not args.no_plot)

    sol_a = np.load(path_a)
    sol_b = np.load(path_b)
    try:
        print_summary(path_a, sol_a, path_b, sol_b)
        if not args.no_plot:
            save_dir = RESULTS if args.save_plots else None
            plot_comparison(path_a, sol_a, path_b, sol_b, save_dir=save_dir)
            if make_gif:
                animate_side_by_side(
                    path_a,
                    sol_a,
                    path_b,
                    sol_b,
                    gif_path=args.gif_path,
                    n_frames=args.gif_frames,
                    show=True,
                )
    finally:
        sol_a.close()
        sol_b.close()


if __name__ == "__main__":
    main()
