import pickle
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import peg_in_hole_2d_cls as cls
import peg_in_hole_pds as pds
import peg_in_hole_impedance_cls as imp_cls
import peg_in_hole_impedance_pds as imp_pds
from peg_in_hole_2d_cls import Q0, Q_REF, PEG, ENVIRONMENT, _world_vertices
from peg_in_hole_comparison import MAIN, IMPEDANCE, COLORS, PREPRINT, TAG, approaches, _extract

N_SAMPLES = 8
SEED = 0
DELTA_MAX = np.array([0.5, 0.3, 0.4])
APPROACHES = MAIN + IMPEDANCE
TOL_ERR = 1e-2
TOL_GAP = -1e-6

OUT_DIR = Path(__file__).parent
CACHE = OUT_DIR / f"peg_in_hole_robustness_results_{TAG}.pkl"


def initial_poses():
    rng = np.random.default_rng(SEED)
    deltas = rng.uniform(-DELTA_MAX, DELTA_MAX, size=(N_SAMPLES - 1, 3))
    return np.vstack([Q0, Q0 + deltas])


def _set_initial_pose(q0):
    for module in (cls, pds, imp_cls, imp_pds):
        module.Q0 = q0


def load_results():
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    return {}


def run_all():
    results = load_results()
    poses = initial_poses()
    try:
        for k, q0 in enumerate(poses):
            for name in APPROACHES:
                if (k, name) in results:
                    continue
                print(f"\n===== sample {k}, {name}, q0 = {np.round(q0, 3)} =====", flush=True)
                _set_initial_pose(q0)
                solve_ocp, opts, is_cls = approaches()[name]
                t0 = time.time()
                try:
                    solver, gd = solve_ocp(opts)
                    res = _extract(solver, gd, is_cls, time.time() - t0)
                except Exception as e:
                    res = {"error": repr(e), "t_total": time.time() - t0}
                res["q0"] = q0
                results[(k, name)] = res
                with open(CACHE, "wb") as f:
                    pickle.dump(results, f)
    finally:
        _set_initial_pose(Q0)
    return results


def _final_error(r):
    return np.linalg.norm(r["x"][-1, :3] - Q_REF) if "x" in r else np.inf


NLP_SUCCESS = ("Solve_Succeeded", "Solved_To_Acceptable_Level")


def _solved(r):
    if PREPRINT:
        return all(status in NLP_SUCCESS for s in r["homotopy"] for status in s["status"])
    return all(s["converged"] for s in r["homotopy"])


def _success(r):
    return "x" in r and _solved(r) and _final_error(r) < TOL_ERR and np.min(r["gap"]) > TOL_GAP


def summary_table(results):
    header = (f"{'approach':16s} {'success':>8s} {'median err':>11s} {'max err':>9s} {'median obj':>11s} "
              f"{'mean it':>8s} {'mean [s]':>9s} {'max [s]':>8s}")
    lines = [header, "-"*len(header)]
    for name in APPROACHES:
        runs = [r for (k, n), r in sorted(results.items()) if n == name]
        if not runs:
            continue
        ok = [r for r in runs if "x" in r]
        err = [_final_error(r) for r in runs]
        it = [sum(sum(s["iter"]) for s in r["homotopy"]) for r in ok]
        t = [r["t_total"] for r in runs]
        lines.append(
            f"{name:16s} {sum(map(_success, runs)):3d}/{len(runs):<4d} {np.median(err):11.2e} {np.max(err):9.2e} "
            f"{np.median([r['objective'] for r in ok]) if ok else np.nan:11.4f} "
            f"{np.mean(it) if it else np.nan:8.0f} {np.mean(t):9.1f} {np.max(t):8.1f}")
    return "\n".join(lines)


def plot_statistics(results):
    names = [n for n in APPROACHES if any(n == m for _, m in results)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, name in enumerate(names):
        runs = sorted((k, r) for (k, n), r in results.items() if n == name)
        ks = np.array([k for k, _ in runs])
        offset = (i - (len(names) - 1)/2)*0.1
        err = np.clip([_final_error(r) for _, r in runs], 1e-8, 10.0)
        ok = np.array([_success(r) for _, r in runs])
        t = np.array([r["t_total"] for _, r in runs])
        axs[0].scatter(ks[ok] + offset, err[ok], color=COLORS[name], marker="o", label=name)
        axs[0].scatter(ks[~ok] + offset, err[~ok], color=COLORS[name], marker="x")
        axs[1].scatter(ks + offset, t, color=COLORS[name], label=name)
    axs[0].axhline(TOL_ERR, color="k", ls="--", lw=0.8)
    axs[0].set_yscale("log")
    axs[0].set_title(r"final error $\|q_T - q_{ref}\|$ (x: failed)")
    axs[1].set_yscale("log")
    axs[1].set_title("total solve time [s]")
    for ax in axs[:2]:
        ax.set_xlabel("sample")
        ax.grid(which="both", alpha=0.4)
    rates = [np.mean([_success(r) for (k, n), r in results.items() if n == name]) for name in names]
    axs[2].bar(range(len(names)), rates, color=[COLORS[n] for n in names])
    axs[2].set_xticks(range(len(names)), names, rotation=30, ha="right")
    axs[2].set_ylim(0, 1)
    axs[2].set_title("success rate")
    axs[2].grid(axis="y", alpha=0.4)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_paths(results):
    names = [n for n in APPROACHES if any(n == m for _, m in results)]
    ncols = 2 if len(names) <= 4 else 3
    nrows = int(np.ceil(len(names)/ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(4.5*ncols, 4.5*nrows), squeeze=False)
    for ax, name in zip(axs.flat, names):
        for P, rho in ENVIRONMENT:
            ax.add_patch(Polygon(_world_vertices(P, rho, 0.0), color="gray"))
        ax.add_patch(Polygon(_world_vertices(PEG, Q_REF[:2], Q_REF[2]), fill=False, ls="--", color="k"))
        for (k, n), r in sorted(results.items()):
            if n != name or "x" not in r:
                continue
            color = "C2" if _success(r) else "C3"
            ax.add_patch(Polygon(_world_vertices(PEG, r["q0"][:2], r["q0"][2]), fill=False, color=color, alpha=0.4))
            ax.plot(r["x"][:, 0], r["x"][:, 1], color=color, alpha=0.8)
            ax.add_patch(Polygon(_world_vertices(PEG, r["x"][-1, :2], r["x"][-1, 2]), color=color, alpha=0.25))
        ax.set_title(name, color=COLORS[name])
        ax.set_aspect("equal")
        ax.set_xlim(-1.5, 5.5)
        ax.set_ylim(-3, 5)
        ax.grid(alpha=0.4)
    for ax in axs.flat[len(names):]:
        ax.axis("off")
    fig.suptitle("paths from perturbed initial poses (green: success, red: failed)")
    fig.tight_layout()
    return fig


def example(plot=True):
    results = run_all()
    print("\n" + summary_table(results))
    if plot:
        plot_statistics(results).savefig(OUT_DIR / f"peg_in_hole_robustness_statistics_{TAG}.png", dpi=150)
        plot_paths(results).savefig(OUT_DIR / f"peg_in_hole_robustness_paths_{TAG}.png", dpi=150)
        plt.show()
    return results


if __name__ == "__main__":
    example()
