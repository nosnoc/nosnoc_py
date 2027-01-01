import pickle
import time
from pathlib import Path

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon

import nosnoc
from nosnoc.model import Polytope2D

import peg_in_hole_2d_cls as cls
import peg_in_hole_pds as pds
import peg_in_hole_comparison as cmp
from peg_in_hole_comparison import MAIN, COLORS, PREPRINT, LINEAR_SOLVER, N_S_FESD, CROSS_COMP
from peg_in_hole_2d_cls import N_STAGES, TAU, PREPRINT_TAU_1, Q_REF, PEG, ENVIRONMENT, ENV_NAMES, _world_vertices

RERUN = False
N_FE = {"off": 4, "on": 2}  # 160 stage points each: n_s = 1 without and n_s = 2 with FESD

T_OBS = 8.0
Q0_OBS = np.array([2.0, 6.4, -np.pi/4])
SMALL_OCTAGON = Polytope2D.regular(8, 0.45/np.cos(np.pi/8), angle_offset=-np.pi/8)
OBSTACLES = [
    (SMALL_OCTAGON, np.array([2.6, 4.7])),
    (SMALL_OCTAGON, np.array([1.0, 2.0])),
]
ENVIRONMENT_OBS = ENVIRONMENT + OBSTACLES
ENV_NAMES_OBS = ENV_NAMES + ["upper obstacle", "lower obstacle"]
WAYPOINTS = [Q0_OBS, np.array([1.2, 4.9, 0.0]), np.array([1.2, 3.7, 0.0]), np.array([2.3, 3.2, 0.0]),
             np.array([2.0, 1.2, 0.0]), Q_REF]

OUT_DIR = Path(__file__).parent
TAG = f"{'preprint' if PREPRINT else 'tau_sigma'}_{LINEAR_SOLVER}_equal_size"
CACHE = OUT_DIR / f"peg_in_hole_obstacles_results_{TAG}.pkl"


def path_guess(t):
    """Piecewise linear pose through the waypoints at constant speed."""
    lengths = np.linalg.norm(np.diff(WAYPOINTS, axis=0)[:, :2], axis=1)
    s = np.concatenate([[0.0], np.cumsum(lengths)])/np.sum(lengths)*T_OBS
    return np.array([np.interp(t, s, [w[k] for w in WAYPOINTS]) for k in range(3)])


def set_initial_guess(solver, gd, is_cls, tau0):
    w = solver.dtp.w
    h = T_OBS/N_STAGES
    n_fe = solver.opts.N_finite_elements[0]
    colloc = solver.dtp.rk.colloc_points()

    def time_of(key):
        ii, jj, kk = key
        if ii == 0:
            return 0.0
        c = 0.0 if kk == 0 else (colloc[kk-1] if kk <= len(colloc) else 1.0)
        return (ii - 1 + (jj - 1 + c)/n_fe)*h

    def velocity(t):
        return (path_guess(min(t + 1e-3, T_OBS)) - path_guess(max(t - 1e-3, 0.0)))/2e-3

    for key in w.x.ind_map:
        t = time_of(key)
        w.x[key](init=np.concatenate([path_guess(t), np.zeros(3)]) if is_cls else path_guess(t))
    for key in w.z.ind_map:
        w.z[key](init=np.ravel(gd.initial_guess(path_guess(time_of(key)), tau0)))
    if not is_cls:
        for (ii,) in w.u.ind_map:
            u = velocity((ii - 0.5)*h)
            w.u[ii](init=u*min(1.0, 0.95*cls.U_MAX/np.linalg.norm(u)))


def _options(module, use_fesd):
    if use_fesd:
        return module.get_default_options(T=T_OBS, use_fesd=True, N_finite_elements=N_FE["on"], n_s=N_S_FESD,
                                          cross_comp_mode=CROSS_COMP)
    return module.get_default_options(T=T_OBS, N_finite_elements=N_FE["off"])


def approaches():
    return {
        "CLS, FESD off": (cls, _options(cls, False), True),
        "CLS, FESD on": (cls, _options(cls, True), True),
        "PDS, FESD off": (pds, _options(pds, False), False),
        "PDS, FESD on": (pds, _options(pds, True), False),
    }


def solve_ocp(module, opts, is_cls):
    tau0 = PREPRINT_TAU_1 if PREPRINT else TAU
    model, gd = module.peg_in_hole_model(relaxed_lp=not PREPRINT, tau0=tau0, environment=ENVIRONMENT_OBS,
                                         q0=Q0_OBS)
    solver = nosnoc.OcpSolver(model, opts, cls.get_solver_options())
    set_initial_guess(solver, gd, is_cls, tau0)
    cls.solve_homotopy(solver, PREPRINT)
    return solver, gd


def run_all():
    cls.LINEAR_SOLVER = LINEAR_SOLVER
    results = {}
    for name, (module, opts, is_cls) in approaches().items():
        print(f"\n===== obstacles, {name} =====", flush=True)
        t0 = time.time()
        solver, gd = solve_ocp(module, opts, is_cls)
        results[name] = cmp._extract(solver, gd, is_cls, time.time() - t0)
    with open(CACHE, "wb") as f:
        pickle.dump(results, f)
    return results


def load_results():
    if RERUN or not CACHE.exists():
        return run_all()
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def contact_table(results):
    header = f"{'approach':16s} " + " ".join(f"{n:>16s}" for n in ENV_NAMES_OBS)
    lines = ["min growth distance / max contact force per obstacle", header, "-"*len(header)]
    for name in MAIN:
        r = results[name]
        lines.append(f"{name:16s} " + " ".join(
            f"{np.min(r['gap'][:, k]):7.1e}/{np.max(r['lambda'][:, k]):7.1e}" for k in range(len(ENV_NAMES_OBS))))
    return "\n".join(lines)


def _draw_scene(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 5.5)
    ax.set_ylim(-2.5, 7.8)
    for k, (P, rho) in enumerate(ENVIRONMENT_OBS):
        ax.add_patch(Polygon(_world_vertices(P, rho, 0.0), color="dimgray" if k >= len(ENVIRONMENT) else "gray"))
    ax.add_patch(Polygon(_world_vertices(PEG, Q_REF[:2], Q_REF[2]), fill=False, ls="--", color="k"))
    ax.add_patch(Polygon(_world_vertices(PEG, Q0_OBS[:2], Q0_OBS[2]), fill=False, ls=":", color="k"))


def plot_setting(show_guess=True):
    fig, ax = plt.subplots(figsize=(5.5, 8))
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 5.5)
    ax.set_ylim(-3.2, 7.8)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.4)
    for k, (P, rho) in enumerate(ENVIRONMENT_OBS):
        new = k >= len(ENVIRONMENT)
        ax.add_patch(Polygon(_world_vertices(P, rho, 0.0), color="C1" if new else "gray", alpha=0.8 if new else 1.0))
    labels = {
        "left octagon": (ENVIRONMENT[0][1], "center"), "right octagon": (ENVIRONMENT[1][1], "center"),
        "floor": (ENVIRONMENT[2][1] + np.array([2.0, 0.0]), "center"),
        "upper obstacle": (OBSTACLES[0][1] + np.array([0.6, 0.0]), "left"),
        "lower obstacle": (OBSTACLES[1][1] + np.array([-0.6, 0.0]), "right"),
    }
    for name, (pos, ha) in labels.items():
        ax.text(*pos, name, ha=ha, va="center", fontsize=8)
    ax.add_patch(Polygon(_world_vertices(PEG, Q0_OBS[:2], Q0_OBS[2]), color="C0", alpha=0.8, label="peg at $q_0$"))
    ax.add_patch(Polygon(_world_vertices(PEG, Q_REF[:2], Q_REF[2]), fill=False, ls="--", lw=1.5, color="k",
                         label=r"target $q_\mathrm{ref}$"))
    ax.plot(*Q0_OBS[:2], "o", color="C0", ms=4)
    ax.plot(*Q_REF[:2], "x", color="k", ms=6)
    if show_guess:
        guess = np.array([path_guess(t) for t in np.linspace(0, T_OBS, 200)])
        ax.plot(guess[:, 0], guess[:, 1], ":", color="C0", label="initial guess (peg center)")
    ax.set_xlabel(r"$\rho_x$")
    ax.set_ylabel(r"$\rho_y$")
    ax.set_title("peg-in-hole with obstacles")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_paths(results, n_snapshots=14):
    fig, axs = plt.subplots(2, 2, figsize=(11, 14))
    fig.suptitle("peg-in-hole with obstacles: peg snapshots and path (dotted: initial guess)")
    guess = np.array([path_guess(t) for t in np.linspace(0, T_OBS, 200)])
    for ax, name in zip(axs.flat, MAIN):
        r = results[name]
        ax.set_title(name)
        ax.grid()
        _draw_scene(ax)
        ax.plot(guess[:, 0], guess[:, 1], ":", color="k", lw=1)
        for k, t in enumerate(np.linspace(0, T_OBS, n_snapshots)):
            q = r["x"][np.argmin(np.abs(r["t_fe"] - t)), :3]
            ax.add_patch(Polygon(_world_vertices(PEG, q[:2], q[2]), fill=False, color=COLORS[name],
                                 alpha=0.25 + 0.75*k/(n_snapshots - 1), lw=1))
        ax.plot(r["x"][:, 0], r["x"][:, 1], color=COLORS[name])
    fig.tight_layout()
    return fig


def plot_contacts(results):
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    fig.suptitle(r"contact forces $\lambda_n$ (solid) and growth distances (dashed)")
    for ax, name in zip(axs.flat, MAIN):
        r = results[name]
        ax.set_title(name)
        ax.grid()
        ax_gap = ax.twinx()
        for k, label in enumerate(ENV_NAMES_OBS):
            ax.plot(r["t_colloc"], r["lambda"][:, k], ".-", ms=3, color=f"C{k}", label=label)
            ax_gap.plot(r["t_fe"], r["gap"][:, k], "--", color=f"C{k}", alpha=0.6)
        ax.set_ylabel(r"$\lambda_n$")
        ax_gap.set_ylabel("growth distance")
        ax_gap.set_ylim(-0.05, 1.5)
        ax.legend(loc="upper left", fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel("$t$")
    fig.tight_layout()
    return fig


def plot_step_sizes(results):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in MAIN:
        r = results[name]
        ax.stairs(r["h"], r["t_fe"], baseline=None, color=COLORS[name], label=name, lw=1.5)
    ax.axhline(T_OBS/(N_STAGES*N_FE["on"]), color="k", ls=":", label="$h_0$ (FESD)")
    ax.set_xlabel("$t$")
    ax.set_ylabel("finite element length $h_n$")
    ax.legend()
    ax.grid()
    fig.tight_layout()
    return fig


def animate(results, gif_path=None):
    fig, axs = plt.subplots(2, 2, figsize=(9, 13))
    t_frames = np.linspace(0, T_OBS, 2*N_STAGES + 1)
    pegs = []
    for ax, name in zip(axs.flat, MAIN):
        ax.set_title(name)
        ax.grid()
        _draw_scene(ax)
        peg = ax.add_patch(Polygon(_world_vertices(PEG, Q0_OBS[:2], Q0_OBS[2]), color=COLORS[name], alpha=0.8))
        pegs.append((results[name], peg))
    fig.tight_layout()

    def update(k):
        for r, peg in pegs:
            q = r["x"][np.argmin(np.abs(r["t_fe"] - t_frames[k])), :3]
            peg.set_xy(_world_vertices(PEG, q[:2], q[2]))
        return [peg for _, peg in pegs]

    anim = FuncAnimation(fig, update, frames=len(t_frames), interval=1000*T_OBS/(len(t_frames) - 1), blit=True)
    if gif_path is not None:
        anim.save(gif_path, writer="pillow", fps=(len(t_frames) - 1)/T_OBS)
    return anim


def example(plot=True):
    results = load_results()
    print("\n" + cmp.summary_table(results, MAIN))
    print("\n" + contact_table(results))
    if plot:
        figs = {
            "paths": plot_paths(results),
            "states": cmp.plot_states(results),
            "contacts": plot_contacts(results),
            "step_sizes": plot_step_sizes(results),
            "timing": cmp.plot_homotopy_timing(results, MAIN),
        }
        figs["states"].suptitle("peg-in-hole with obstacles: peg pose (dashed: target)")
        for key, fig in figs.items():
            fig.savefig(OUT_DIR / f"peg_in_hole_obstacles_{key}_{TAG}.png", dpi=150)
        animate(results, gif_path=OUT_DIR / f"peg_in_hole_obstacles_{TAG}.gif")
        plt.show()
    return results


if __name__ == "__main__":
    example()
