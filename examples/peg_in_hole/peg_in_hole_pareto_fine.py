"""Solver time of implicit Euler and FESD at equal accuracy for the PDS, with a smaller final relaxation sigma."""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import peg_in_hole_2d_cls as cls
import peg_in_hole_comparison as cmp
import peg_in_hole_pareto as pareto
import peg_in_hole_pds as pds
import peg_in_hole_validation as val
from peg_in_hole_2d_cls import Q0
from peg_in_hole_plateau import SIGMA_5
from peg_in_hole_time_stepping import simulate

SWEEP = [("FESD on", 2), ("FESD off", 4), ("FESD on", 4), ("FESD off", 8), ("FESD off", 16), ("FESD on", 8),
         ("FESD on", 12), ("FESD off", 32), ("FESD on", 16), ("FESD off", 64)]
SIGMAS = (SIGMA_5, 0.1*SIGMA_5, 0.01*SIGMA_5)
STEPS = (512, 1024)
TARGET = 1e-3
LABEL_OFFSETS = {("FESD off", 32): (-14, -12)}

OUT = Path(__file__).with_name("peg_in_hole_pareto_fine")
CACHE = OUT.with_name(OUT.name + "_results.pkl")


def _solver_stats(solver):
    stats = solver.dtp.solver.stats
    return dict(t_wall=sum(stats["t_wall"]), iter=stats["nlp_stats"][-1]["iter_count"],
                status=stats["nlp_stats"][-1]["return_status"])


def _plan(r):
    return dict(q=val._stage_states(r), u=r["u"], objective=r["objective"])


def solve_once(name, n_fe):
    solver, gd = pds.solve_ocp(pareto._options(name, n_fe), preprint=True)
    r = cmp._extract(solver, gd, False, None)
    steps = [dict(t_wall=sum(s["t_wall"]), iter=s["iter"][-1], status=s["status"][-1]) for s in r["homotopy"]]
    plans = [_plan(r)]
    for sigma in SIGMAS[1:]:
        solver.warmstart(duals=True)
        solver.solver_opts.sigma_0 = solver.solver_opts.sigma_N = sigma
        solver.solve()
        steps.append(_solver_stats(solver))
        plans.append(_plan(cmp._extract(solver, gd, False, None)))
    return dict(steps=steps, n_w=r["n_w"], plans=plans)


def solve_plan(name, n_fe):
    times = []
    for _ in range(pareto.N_REPEAT):
        r = solve_once(name, n_fe)
        times.append([s["t_wall"] for s in r["steps"]])
        if np.sum(times) > pareto.T_REPEAT_MAX:
            break
    return r | dict(times=np.array(times))


def resimulate(u, steps):
    return simulate(Q0, u, False, steps)[0][:, :3]


def _save(results):
    with open(CACHE, "wb") as f:
        pickle.dump(results, f)


def load_results(sweep=SWEEP):
    cls.LINEAR_SOLVER = pareto.LINEAR_SOLVER
    results = {}
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            results = pickle.load(f)
    for key in sweep:
        if key not in results:
            print(f"===== {key} =====", flush=True)
            results[key] = solve_plan(*key)
            _save(results)
    jobs = [(key, k, steps) for key in results for k in range(len(SIGMAS)) for steps in STEPS
            if steps not in results[key]["plans"][k].get("sim", {})]
    if jobs:
        with ProcessPoolExecutor(pareto.N_WORKERS) as pool:
            sims = pool.map(resimulate, [results[key]["plans"][k]["u"] for key, k, _ in jobs], [j[2] for j in jobs])
            for (key, k, steps), q in zip(jobs, sims):
                results[key]["plans"][k].setdefault("sim", {})[steps] = q
        _save(results)
    return results


def metrics(r, k):
    """Plan k: after the five homotopy steps and k additional solves with smaller sigma."""
    plan = r["plans"][k]
    dist = lambda a, b: np.linalg.norm(a - b, axis=1).max()
    return dict(t=np.median(r["times"][:, :5 + k].sum(axis=1)), deviation=dist(plan["q"], plan["sim"][STEPS[1]]),
                ref_change=dist(plan["sim"][STEPS[0]], plan["sim"][STEPS[1]]), objective=plan["objective"],
                iters=sum(s["iter"] for s in r["steps"][:5 + k]),
                solved=sum(s["status"] == "Solve_Succeeded" for s in r["steps"][:5 + k]))


def summary_table(results):
    lines = [f"{'method':9s} {'N_FE':>4s} {'sigma':>8s} {'n_w':>7s} {'t [s]':>7s} {'iter':>5s} {'objective':>9s} "
             f"{'deviation':>9s} {'ref conv.':>9s}  NLPs  runs"]
    for name in pareto.STYLES:
        for key in sorted(k for k in results if k[0] == name):
            for k, sigma in enumerate(SIGMAS):
                m = metrics(results[key], k)
                lines.append(f"{name:9s} {key[1]:4d} {sigma:8.1e} {results[key]['n_w']:7d} {m['t']:7.1f} {m['iters']:5d} "
                             f"{m['objective']:9.3f} {m['deviation']:9.2e} {m['ref_change']:9.1e}   {m['solved']}/{5 + k}"
                             f"  {len(results[key]['times'])}")
    return "\n".join(lines)


def plot(results):
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for name, style in pareto.STYLES.items():
        keys = sorted(k for k in results if k[0] == name)
        points = np.array([[metrics(results[key], len(SIGMAS) - 1)[k] for k in ("t", "deviation")] for key in keys])
        ax.loglog(points[:, 0], points[:, 1], lw=1.5, ms=7, mec="white", mew=1.0, **style)
        for key, point in zip(keys, points):
            ax.annotate(f"{key[1]}", point, xytext=LABEL_OFFSETS.get(key, (6, 5)), textcoords="offset points", fontsize=8, color="0.25")
    ax.axhline(TARGET, color="0.4", ls="--", lw=1.0)
    ax.set_xlabel(r"solver time $t_\mathrm{NLP}$ [s]")
    ax.set_ylabel("open-loop deviation")
    ax.grid(which="major", color="0.9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, title=r"labels: $N_\mathrm{FE}$", title_fontsize=8)
    fig.tight_layout()
    return fig


def example():
    results = load_results()
    print("\n" + summary_table(results))
    fig = plot(results)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT.with_suffix(f".{suffix}"), dpi=200)
    plt.show()
    return results


if __name__ == "__main__":
    if len(sys.argv) > 1:
        load_results([k for k in SWEEP if k[1] <= int(sys.argv[1])])
    else:
        example()
