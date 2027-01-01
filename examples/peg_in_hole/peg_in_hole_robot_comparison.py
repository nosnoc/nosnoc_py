import pickle
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon

import peg_in_hole_2d_cls as cls
import peg_in_hole_comparison as cmp
import peg_in_hole_robot as robot
from peg_in_hole_comparison import MAIN, COLORS, PREPRINT, LINEAR_SOLVER, N_S_FESD, CROSS_COMP
from peg_in_hole_2d_cls import T, N_STAGES, Q0, Q_REF, PEG, ENVIRONMENT, _world_vertices

RERUN = False
N_FE = {"off": 4, "on": 2}  # 160 stage points each: n_s = 1 without and n_s = 2 with FESD

OUT_DIR = Path(__file__).parent
TAG = f"{'preprint' if PREPRINT else 'tau_sigma'}_{LINEAR_SOLVER}_equal_size"
CACHE = OUT_DIR / f"peg_in_hole_robot_comparison_results_{TAG}.pkl"


def _options(model, use_fesd):
    if use_fesd:
        return robot.get_default_options(model, use_fesd=True, N_finite_elements=N_FE["on"], n_s=N_S_FESD,
                                         cross_comp_mode=CROSS_COMP)
    return robot.get_default_options(model, N_finite_elements=N_FE["off"])


def approaches():
    return {
        "CLS, FESD off": ("cls", _options("cls", False)),
        "CLS, FESD on": ("cls", _options("cls", True)),
        "PDS, FESD off": ("pds", _options("pds", False)),
        "PDS, FESD on": ("pds", _options("pds", True)),
    }


def run_all():
    cls.LINEAR_SOLVER = LINEAR_SOLVER
    results = {}
    for name, (model, opts) in approaches().items():
        print(f"\n===== robot, {name} =====", flush=True)
        t0 = time.time()
        solver, gd = robot.solve_ocp(opts, model=model, preprint=PREPRINT)
        r = cmp._extract(solver, gd, model == "cls", time.time() - t0)
        r["theta"] = r["x"][:, 6:9] if model == "cls" else r["x"][:, 3:6]
        r["q_r"] = np.array([np.ravel(robot.reference_pose(th)) for th in r["theta"]])
        results[name] = r
    with open(CACHE, "wb") as f:
        pickle.dump(results, f)
    return results


def load_results():
    if RERUN or not CACHE.exists():
        return run_all()
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def robot_table(results):
    header = (f"{'approach':16s} {'max contact force':>18s} {'max wrist |drho|':>17s} {'max wrist |dtheta|':>19s} "
              f"{'|u| = u_max':>12s}")
    lines = [header, "-"*len(header)]
    for name in MAIN:
        r = results[name]
        deflection = r["q_r"] - r["x"][:, :3]
        saturated = np.mean(np.isclose(np.abs(r["u"]), robot.OMEGA_MAX, atol=1e-4))
        lines.append(f"{name:16s} {np.max(r['lambda']):18.3e} {np.max(np.linalg.norm(deflection[:, :2], axis=1)):17.3f} "
                     f"{np.max(np.abs(deflection[:, 2])):19.3f} {100*saturated:11.1f}%")
    return "\n".join(lines)


def _draw_scene(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-2, 7)
    ax.set_ylim(-3, 6.5)
    for P, rho in ENVIRONMENT:
        ax.add_patch(Polygon(_world_vertices(P, rho, 0.0), color="gray"))
    ax.add_patch(Polygon(_world_vertices(PEG, Q_REF[:2], Q_REF[2]), fill=False, ls="--", color="k"))
    ax.plot(*robot.BASE, "ks", ms=10)


def plot_paths(results, n_snapshots=6):
    fig, axs = plt.subplots(2, 2, figsize=(12, 12))
    fig.suptitle("robot arm peg-in-hole: arm and peg snapshots, peg path")
    for ax, name in zip(axs.flat, MAIN):
        r = results[name]
        ax.set_title(name)
        ax.grid()
        _draw_scene(ax)
        for k, t in enumerate(np.linspace(0, T, n_snapshots)):
            idx = np.argmin(np.abs(r["t_fe"] - t))
            alpha = 0.2 + 0.8*k/(n_snapshots - 1)
            ax.plot(*robot.joint_positions(r["theta"][idx]).T, "o-", color="k", lw=2, ms=4, alpha=alpha)
            q = r["x"][idx, :3]
            ax.add_patch(Polygon(_world_vertices(PEG, q[:2], q[2]), color=COLORS[name], alpha=alpha))
        ax.plot(r["x"][:, 0], r["x"][:, 1], color=COLORS[name])
        ax.plot(r["q_r"][:, 0], r["q_r"][:, 1], ":", color=COLORS[name])
    fig.tight_layout()
    return fig


def plot_robot_states(results):
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    t_stages = np.linspace(0, T, N_STAGES + 1)
    for name in MAIN:
        r = results[name]
        deflection = r["q_r"] - r["x"][:, :3]
        axs[0, 0].plot(r["t_fe"], np.linalg.norm(r["x"][:, :2] - Q_REF[:2], axis=1), color=COLORS[name], label=name)
        axs[0, 1].stairs(np.linalg.norm(r["u"], axis=1), t_stages, color=COLORS[name], label=name)
        axs[1, 0].plot(r["t_fe"], np.linalg.norm(deflection[:, :2], axis=1), color=COLORS[name], label=name)
        axs[1, 1].plot(r["t_fe"], deflection[:, 2], color=COLORS[name], label=name)
    axs[0, 0].set_title(r"distance of the peg to the target $\|\rho_c - \rho_{ref}\|$")
    axs[0, 1].set_title(r"joint velocity norm $\|\dot\vartheta\|$")
    axs[1, 0].set_title(r"wrist deflection $\|\rho_r - \rho_c\|$")
    axs[1, 1].set_title(r"wrist deflection $\theta_r - \theta_c$")
    for ax in axs.flat:
        ax.grid()
        ax.legend(fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("$t$")
    fig.tight_layout()
    return fig


def animate(results, gif_path=None):
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    t_frames = np.linspace(0, T, 2*N_STAGES + 1)
    artists = []
    for ax, name in zip(axs.flat, MAIN):
        ax.set_title(name)
        ax.grid()
        _draw_scene(ax)
        reference = ax.add_patch(Polygon(_world_vertices(PEG, Q0[:2], Q0[2]), fill=False, ls=":", color="k"))
        peg = ax.add_patch(Polygon(_world_vertices(PEG, Q0[:2], Q0[2]), color=COLORS[name], alpha=0.8))
        (arm,) = ax.plot([], [], "o-", color="k", lw=3, ms=5)
        artists.append((results[name], reference, peg, arm))
    fig.tight_layout()

    def update(k):
        out = []
        for r, reference, peg, arm in artists:
            idx = np.argmin(np.abs(r["t_fe"] - t_frames[k]))
            q, q_r = r["x"][idx, :3], r["q_r"][idx]
            arm.set_data(*robot.joint_positions(r["theta"][idx]).T)
            reference.set_xy(_world_vertices(PEG, q_r[:2], q_r[2]))
            peg.set_xy(_world_vertices(PEG, q[:2], q[2]))
            out += [reference, peg, arm]
        return out

    anim = FuncAnimation(fig, update, frames=len(t_frames), interval=1000*T/(len(t_frames) - 1), blit=True)
    if gif_path is not None:
        anim.save(gif_path, writer="pillow", fps=(len(t_frames) - 1)/T)
    return anim


def example(plot=True):
    results = load_results()
    print("\n" + cmp.summary_table(results, MAIN))
    print("\n" + robot_table(results))
    if plot:
        figs = {
            "paths": plot_paths(results),
            "robot_states": plot_robot_states(results),
            "states": cmp.plot_states(results),
            "contacts": cmp.plot_contacts(results),
            "step_sizes": cmp.plot_step_sizes(results),
            "timing": cmp.plot_homotopy_timing(results, MAIN),
        }
        figs["states"].suptitle("robot arm: peg pose (dashed: target)")
        figs["contacts"].suptitle(r"robot arm: contact forces $\lambda_n$ (solid) and growth distances (dashed)")
        for key, fig in figs.items():
            fig.savefig(OUT_DIR / f"peg_in_hole_robot_comparison_{key}_{TAG}.png", dpi=150)
        animate(results, gif_path=OUT_DIR / f"peg_in_hole_robot_comparison_{TAG}.gif")
        plt.show()
    return results


if __name__ == "__main__":
    example()
