import os
import pickle
import time
from functools import partial
from pathlib import Path

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon

import nosnoc
import peg_in_hole_2d_cls as cls
import peg_in_hole_pds as pds
import peg_in_hole_impedance_cls as imp_cls
import peg_in_hole_impedance_pds as imp_pds
from peg_in_hole_2d_cls import T, N_STAGES, TAUS, Q0, Q_REF, PEG, ENVIRONMENT, ENV_NAMES, _world_vertices

RERUN = False
PREPRINT = True
LINEAR_SOLVER = "ma27"  # "ma27" requires the activated env_ccopt
CCOPT = os.environ.get("PEG_IN_HOLE_CCOPT") == "1"  # CCOpt with one MPCC solve per tau, requires env_ccopt
if CCOPT:
    PREPRINT = False
N_FE = 2
N_S_FESD = 2
CROSS_COMP = nosnoc.CrossComplementarityMode[os.environ.get("PEG_IN_HOLE_CROSS_COMP", "FE_FE")]

OUT_DIR = Path(__file__).parent
TAG = "ccopt_tau" if CCOPT else f"{'preprint' if PREPRINT else 'tau_sigma'}_{LINEAR_SOLVER}"
if CROSS_COMP != nosnoc.CrossComplementarityMode.FE_FE:
    TAG += f"_{CROSS_COMP.name.lower()}"
CACHE = OUT_DIR / f"peg_in_hole_comparison_results_{TAG}.pkl"

MAIN = ["CLS, FESD off", "CLS, FESD on", "PDS, FESD off", "PDS, FESD on"]
IMPEDANCE = ["impedance CLS", "impedance PDS"]
COLORS = {"CLS, FESD off": "C0", "CLS, FESD on": "C1", "PDS, FESD off": "C2", "PDS, FESD on": "C3",
          "impedance CLS": "C4", "impedance PDS": "C5"}


def _options(module, use_fesd):
    if use_fesd:
        return module.get_default_options(use_fesd=True, N_finite_elements=N_FE, n_s=N_S_FESD,
                                          cross_comp_mode=CROSS_COMP)
    return module.get_default_options(N_finite_elements=N_FE)


def approaches():
    cls.LINEAR_SOLVER = LINEAR_SOLVER
    cls.CCOPT = CCOPT
    solve = {m: partial(m.solve_ocp, preprint=PREPRINT) for m in (cls, pds, imp_cls, imp_pds)}
    return {
        "CLS, FESD off": (solve[cls], _options(cls, False), True),
        "CLS, FESD on": (solve[cls], _options(cls, True), True),
        "PDS, FESD off": (solve[pds], _options(pds, False), False),
        "PDS, FESD on": (solve[pds], _options(pds, True), False),
        "impedance CLS": (solve[imp_cls], cls.get_default_options(), True),
        "impedance PDS": (solve[imp_pds], pds.get_default_options(), False),
    }


def _homotopy_stats(solver):
    """Per tau step: wall time, sigma, IPOPT iterations and status of every NLP solve of the sigma homotopy."""
    if CCOPT:
        return [{
            "t_wall": [s["wall_time_total"]],
            "sigma": [0.0],
            "iter": [s["ccopt_stats"]["iter_count"]],
            "status": [s["ccopt_stats"]["unified_return_status"]],
            "converged": s["converged"],
        } for s in solver.tau_stats]
    return [{
        "t_wall": list(s["t_wall"]),
        "sigma": list(s["sigma"]),
        "iter": [nlp["iter_count"] for nlp in s["nlp_stats"]],
        "status": [nlp["return_status"] for nlp in s["nlp_stats"]],
        "converged": s["converged"],
    } for s in solver.tau_stats]


def _extract(solver, gd, is_cls, t_total):
    if is_cls:
        t_fe, x_fe = cls._fe_end_states(solver)
    else:
        t_fe, x_fe = solver.get_time_grid(), solver.get("x")
    f_c_fun = ca.Function("f_c", [gd.z], [gd.f_c])
    res = {
        "t_fe": t_fe,
        "x": x_fe,
        "u": np.reshape(solver.get("u"), (N_STAGES, -1)),
        "t_colloc": (t_fe[:-1, None] + np.outer(np.diff(t_fe), solver.dtp.rk.colloc_points())).ravel(),
        "lambda": np.array(solver.get_full("lambda_normal")),
        "gap": np.array([np.ravel(f_c_fun(z)) for z in solver.get("z")]),
        "h": np.diff(t_fe),
        "objective": np.asarray(solver.get_objective()).item(),
        "homotopy": _homotopy_stats(solver),
        "t_total": t_total,
        "n_w": solver.dtp.w.sym.numel(),
        "n_comp": solver.dtp.G.sym.numel(),
    }
    if is_cls and solver.opts.use_fesd:
        impulses = []
        for ii in range(1, solver.opts.N_stages+1):
            for jj in range(1, solver.opts.N_finite_elements[ii-1]+1):
                impulses.append(np.ravel(solver.dtp.w.Lambda_normal[ii,jj].res))
        res["Lambda"] = np.array(impulses)
    return res


def run_all():
    results = {}
    for name, (solve_ocp, opts, is_cls) in approaches().items():
        print(f"\n===== {name} =====")
        t0 = time.time()
        solver, gd = solve_ocp(opts)
        results[name] = _extract(solver, gd, is_cls, time.time() - t0)
    with open(CACHE, "wb") as f:
        pickle.dump(results, f)
    return results


def load_results():
    if RERUN or not CACHE.exists():
        return run_all()
    with open(CACHE, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------ summary

def summary_table(results, names):
    header = (f"{'approach':16s} {'objective':>10s} {'|q_T-q_ref|':>12s} {'min gap':>10s} {'h min/max':>15s} "
              f"{'#w':>6s} {'#comp':>6s} {'NLPs':>5s} {'IPOPT it':>9s} {'NLP [s]':>9s} {'total [s]':>10s} conv")
    lines = [header, "-"*len(header)]
    for name in names:
        r = results[name]
        hom = r["homotopy"]
        lines.append(
            f"{name:16s} {r['objective']:10.4f} {np.linalg.norm(r['x'][-1, :3] - Q_REF):12.2e} "
            f"{np.min(r['gap']):10.2e} {np.min(r['h']):7.4f}/{np.max(r['h']):.4f} "
            f"{r['n_w']:6d} {r['n_comp']:6d} {sum(len(s['t_wall']) for s in hom):5d} "
            f"{sum(sum(s['iter']) for s in hom):9d} {sum(sum(s['t_wall']) for s in hom):9.2f} {r['t_total']:10.2f} "
            f"{all(s['converged'] for s in hom)}")
    return "\n".join(lines)


# ------------------------------------------------------------------ 2x2 comparison

def _grid(title):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    fig.suptitle(title)
    for ax, name in zip(axs.flat, MAIN):
        ax.set_title(name)
        ax.grid()
    return fig, axs


def _draw_environment(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-2, 6)
    ax.set_ylim(-3, 5)
    for P, rho in ENVIRONMENT:
        ax.add_patch(Polygon(_world_vertices(P, rho, 0.0), color="gray"))
    ax.add_patch(Polygon(_world_vertices(PEG, Q_REF[:2], Q_REF[2]), fill=False, ls="--", color="k"))


def plot_paths(results):
    fig, axs = _grid("peg path (snapshots every control stage)")
    for ax, name in zip(axs.flat, MAIN):
        r = results[name]
        _draw_environment(ax)
        stage_idx = [np.argmin(np.abs(r["t_fe"] - t)) for t in np.linspace(0, T, N_STAGES+1)]
        for k, idx in enumerate(stage_idx):
            q = r["x"][idx, :3]
            ax.add_patch(Polygon(_world_vertices(PEG, q[:2], q[2]), fill=False, color=COLORS[name],
                                 alpha=0.15 + 0.85*k/N_STAGES, lw=0.8))
        ax.plot(r["x"][:, 0], r["x"][:, 1], color=COLORS[name])
    fig.tight_layout()
    return fig


def plot_states(results):
    fig, axs = _grid("peg pose (dashed: target)")
    for ax, name in zip(axs.flat, MAIN):
        r = results[name]
        for k, label in enumerate([r"$\rho_x$", r"$\rho_y$", r"$\theta$"]):
            ax.plot(r["t_fe"], r["x"][:, k], color=f"C{k}", label=label)
            ax.axhline(Q_REF[k], color=f"C{k}", ls="--", alpha=0.5)
        ax.legend(loc="upper right")
    for ax in axs[1]:
        ax.set_xlabel("$t$")
    fig.tight_layout()
    return fig


def plot_contacts(results):
    """Contact multipliers (left axis) and growth distances (right axis, dashed)."""
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle(r"contact multipliers $\lambda_n$ (solid, CLS: force, PDS: velocity multiplier) "
                 r"and growth distances (dashed)")
    for ax, name in zip(axs.flat, MAIN):
        r = results[name]
        ax.set_title(name)
        ax.grid()
        ax_gap = ax.twinx()
        for k in range(r["lambda"].shape[1]):
            ax.plot(r["t_colloc"], r["lambda"][:, k], ".-", ms=3, color=f"C{k}", label=ENV_NAMES[k])
            ax_gap.plot(r["t_fe"], r["gap"][:, k], "--", color=f"C{k}", alpha=0.6)
            if "Lambda" in r:
                hit = r["Lambda"][:, k] > 1e-6
                ax.plot(r["t_fe"][:-1][hit], r["Lambda"][hit, k], "x", color=f"C{k}", ms=8)
        ax.set_ylabel(r"$\lambda_n$")
        ax_gap.set_ylabel("growth distance")
        ax_gap.set_ylim(bottom=-0.05)
        ax.legend(loc="upper left", fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("$t$")
    fig.tight_layout()
    return fig


def plot_step_sizes(results):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in MAIN:
        r = results[name]
        ax.stairs(r["h"], r["t_fe"], baseline=None, color=COLORS[name], label=name, lw=1.5)
    ax.axhline(T/(N_STAGES*N_FE), color="k", ls=":", label="$h_0$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("finite element length $h_n$")
    ax.set_title("finite element lengths (constant without FESD)")
    ax.legend()
    ax.grid()
    fig.tight_layout()
    return fig


def animate(results, gif_path=None):
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    t_frames = np.linspace(0, T, N_STAGES*N_FE + 1)
    pegs = []
    for ax, name in zip(axs.flat, MAIN):
        _draw_environment(ax)
        ax.set_title(name)
        pegs.append(ax.add_patch(Polygon(_world_vertices(PEG, Q0[:2], Q0[2]), color=COLORS[name], alpha=0.8)))
    fig.tight_layout()

    def pose(name, t):
        r = results[name]
        return np.array([np.interp(t, r["t_fe"], r["x"][:, k]) for k in range(3)])

    def update(i):
        for peg, name in zip(pegs, MAIN):
            q = pose(name, t_frames[i])
            peg.set_xy(_world_vertices(PEG, q[:2], q[2]))
        return pegs

    anim = FuncAnimation(fig, update, frames=len(t_frames), interval=1000*T/(len(t_frames)-1), blit=True)
    if gif_path is not None:
        anim.save(gif_path, writer="pillow", fps=(len(t_frames)-1)/T)
    return anim


# ------------------------------------------------------------------ impedance

def plot_impedance(results):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle("impedance controlled peg: CLS (solid) vs PDS (dashed)")
    styles = {"impedance CLS": "-", "impedance PDS": "--"}
    q_r_idx = {"impedance CLS": slice(6, 9), "impedance PDS": slice(3, 6)}
    t_stages = np.linspace(0, T, N_STAGES+1)
    for name in IMPEDANCE:
        r = results[name]
        ls = styles[name]
        for k, label in enumerate([r"\rho_x", r"\rho_y", r"\theta"]):
            axs[0, 0].plot(r["t_fe"], r["x"][:, k], ls, color=f"C{k}", label=f"${label}$ {name.split()[1]}")
            axs[0, 0].plot(r["t_fe"], r["x"][:, q_r_idx[name]][:, k], ls, color=f"C{k}", alpha=0.3)
            axs[0, 1].stairs(r["u"][:, k], t_stages, ls=ls, color=f"C{k}", label=f"$v_{{r,{label[1:]}}}$ {name.split()[1]}")
        for k in range(r["lambda"].shape[1]):
            axs[1, 0].plot(r["t_colloc"], r["lambda"][:, k], ls, color=f"C{k}", label=f"{ENV_NAMES[k]} {name.split()[1]}")
            axs[1, 1].plot(r["t_fe"], r["gap"][:, k], ls, color=f"C{k}", label=f"{ENV_NAMES[k]} {name.split()[1]}")
    axs[0, 0].axhline(Q_REF[0], color="k", lw=0.5)
    axs[0, 0].set_title("compliant pose (faint: reference pose)")
    axs[0, 1].set_title("controls (reference velocity)")
    axs[1, 0].set_title(r"contact force $\lambda_n$")
    axs[1, 1].set_title("growth distances")
    axs[1, 1].axhline(0.0, color="k", lw=0.8)
    for ax in axs.flat:
        ax.grid()
        ax.legend(loc="upper right", fontsize=7, ncol=2)
    for ax in axs[1]:
        ax.set_xlabel("$t$")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ solver timing

def plot_homotopy_timing(results, names):
    """Wall time and IPOPT iterations of every NLP solve, tau steps separated by vertical lines."""
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    n_max = 0
    for name in names:
        hom = results[name]["homotopy"]
        t_wall = np.concatenate([s["t_wall"] for s in hom])
        iters = np.concatenate([s["iter"] for s in hom])
        steps = np.arange(1, len(t_wall)+1)
        n_max = max(n_max, len(t_wall))
        label = f"{name} (total {t_wall.sum():.1f} s)"
        axs[0].plot(steps, t_wall, "o-", ms=4, color=COLORS[name], label=label)
        axs[1].plot(steps, iters, "o-", ms=4, color=COLORS[name], label=name)
        axs[2].plot(steps, np.cumsum(t_wall), "-", color=COLORS[name], label=name)
        if not PREPRINT:
            tau_ends = np.cumsum([len(s["t_wall"]) for s in hom])[:-1] + 0.5
            for x in tau_ends:
                axs[0].axvline(x, color=COLORS[name], ls=":", alpha=0.4)
    axs[0].set_ylabel("wall time per NLP [s]")
    axs[0].set_yscale("log")
    if CCOPT:
        axs[0].set_title(r"solver time per homotopy step (CCOpt, one MPCC solve per $\tau$ = "
                         + ", ".join(f"{t:.0e}" for t in TAUS) + ")")
    elif PREPRINT:
        axs[0].set_title(r"solver time per homotopy step (preprint: $\tau$, $\sigma$, $\mu_{init}$ reduced together, "
                         f"IPOPT with {LINEAR_SOLVER.upper()})")
    else:
        axs[0].set_title(r"solver time per homotopy step ($\sigma$ steps inside $\tau$ = "
                         + ", ".join(f"{t:.0e}" for t in TAUS) + r"; dotted: next $\tau$, "
                         f"IPOPT with {LINEAR_SOLVER.upper()})")
    axs[1].set_ylabel("IPOPT iterations")
    axs[2].set_ylabel("cumulative wall time [s]")
    axs[2].set_xlabel(r"homotopy step (NLP solve)")
    axs[2].set_xticks(range(1, n_max+1, max(1, n_max//25)))
    for ax in axs:
        ax.grid()
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def example(plot=True):
    results = load_results()
    print("\n" + summary_table(results, MAIN))
    print("\n" + summary_table(results, IMPEDANCE))
    if plot:
        figs = {
            "paths": plot_paths(results),
            "states": plot_states(results),
            "contacts": plot_contacts(results),
            "step_sizes": plot_step_sizes(results),
            "impedance": plot_impedance(results),
            "timing": plot_homotopy_timing(results, MAIN + IMPEDANCE),
        }
        for key, fig in figs.items():
            fig.savefig(OUT_DIR / f"peg_in_hole_comparison_{key}_{TAG}.png", dpi=150)
        anim = animate(results, gif_path=OUT_DIR / f"peg_in_hole_comparison_{TAG}.gif")
        plt.show()
    return results


if __name__ == "__main__":
    example()
