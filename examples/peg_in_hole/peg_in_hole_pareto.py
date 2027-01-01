import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import peg_in_hole_2d_cls as cls
import peg_in_hole_pds as pds
import peg_in_hole_comparison as cmp
import peg_in_hole_time_stepping as ts
import peg_in_hole_validation as val
from peg_in_hole_2d_cls import Q_REF

RERUN = False
LINEAR_SOLVER = "ma27"  # "ma27" requires the activated env_ccopt
SCENARIO = "basic"
N_FE_SWEEP = {"FESD off": (1, 2, 4, 8, 16), "FESD on": (2, 3, 4, 5, 6, 8)}
N_REPEAT = 3
T_REPEAT_MAX = 60.0  # no further repetition once the solves of a plan took this long
MODULES = {"pds": pds, "cls": cls}
SUBSTEPS = {"pds": (8, 16), "cls": (512, 1024)}  # per control stage, FESD integrator (PDS) and time stepping (CLS)
N_WORKERS = 4
SUCCESS_TOL = 1e-2

OUT_DIR = Path(__file__).parent
STYLES = {
    "FESD off": dict(color="#0072B2", marker="o", label=r"implicit Euler ($n_\mathrm{s} = 1$)"),
    "FESD on": dict(color="#D55E00", marker="s", label=r"FESD ($n_\mathrm{s} = 2$)"),
}
LABEL_OFFSETS = {"pds": {("FESD on", 5): (-9, 5)}, "cls": {}}


def _suffix(model):
    return "" if model == "pds" else f"_{model}"


def _cache(model):
    return OUT_DIR / f"peg_in_hole_pareto_results{_suffix(model)}.pkl"


def _options(name, n_fe, module=pds):
    if name == "FESD on":
        return module.get_default_options(use_fesd=True, N_finite_elements=n_fe, n_s=cmp.N_S_FESD,
                                          cross_comp_mode=cmp.CROSS_COMP)
    return module.get_default_options(N_finite_elements=n_fe)


def solve_plan(model, name, n_fe):
    """OCP solution and the solver time of every repetition, summed over the homotopy."""
    cls.LINEAR_SOLVER = LINEAR_SOLVER
    t_nlp = []
    for _ in range(N_REPEAT):
        t0 = time.time()
        solver, gd = MODULES[model].solve_ocp(_options(name, n_fe, MODULES[model]), preprint=True)
        r = cmp._extract(solver, gd, model == "cls", time.time() - t0)
        t_nlp.append(sum(sum(s["t_wall"]) for s in r["homotopy"]))
        if sum(t_nlp) > T_REPEAT_MAX:
            break
    r["t_nlp"] = t_nlp
    return r


def resimulate(model, key, r):
    """Open-loop simulation of the planned controls."""
    cls.LINEAR_SOLVER = LINEAR_SOLVER
    out = {}
    for substeps in SUBSTEPS[model]:
        if model == "cls":
            out[substeps] = ts.simulate(r["x"][0], r["u"], True, substeps)[0], 0
        else:
            out[substeps] = val.open_loop(r, False, val.SCENARIOS[SCENARIO], substeps)
    return key, out


def _load(model):
    if RERUN or not _cache(model).exists():
        return {}
    with open(_cache(model), "rb") as f:
        return pickle.load(f)


def _save(model, results):
    with open(_cache(model), "wb") as f:
        pickle.dump(results, f)


def load_results(model):
    """Results of the sweep, only the missing plans are solved and re-simulated."""
    keys = [(name, n_fe) for name, sweep in N_FE_SWEEP.items() for n_fe in sweep]
    results = _load(model)
    for key in keys:
        if key not in results:
            print(f"===== OCP {model}: {key} =====", flush=True)
            results[key] = solve_plan(model, *key)
            _save(model, results)
    missing = [key for key in keys if "sim" not in results[key]]
    if missing:
        with ProcessPoolExecutor(N_WORKERS) as pool:
            for future in as_completed([pool.submit(resimulate, model, key, results[key]) for key in missing]):
                key, results[key]["sim"] = future.result()
                print(f"===== re-simulated {model}: {key} =====", flush=True)
                _save(model, results)
    return {key: results[key] for key in keys}


def metrics(r):
    q_ocp = val._stage_states(r)[:, :3]
    (x_coarse, _), (x_sim, unconverged) = (r["sim"][k] for k in sorted(r["sim"]))
    q_coarse, q_sim = x_coarse[:, :3], x_sim[:, :3]
    return dict(
        t_nlp=np.median(r["t_nlp"]),
        iters=sum(sum(s["iter"]) for s in r["homotopy"]),
        status=[s["status"][-1] for s in r["homotopy"]],
        objective=r["objective"],
        deviation=np.linalg.norm(q_ocp - q_sim, axis=1).max(),
        err_plan=np.linalg.norm(q_ocp[-1] - Q_REF),
        err_sim=np.linalg.norm(q_sim[-1] - Q_REF),
        ref_change=np.linalg.norm(q_coarse - q_sim, axis=1).max(),
        unconverged=unconverged,
    )


def path_difference(results, key, ref=("FESD on", 8)):
    q, q_ref = (val._stage_states(results[k])[:, :3] for k in (key, ref))
    return np.linalg.norm(q - q_ref, axis=1).max()


def summary_table(results):
    lines = [f"{'method':9s} {'N_FE':>4s} {'t_nlp [s]':>9s} {'(min-max)':>13s} {'iter':>5s} {'objective':>9s} "
             f"{'open loop':>9s} {'err plan':>9s} {'err sim':>9s} {'ref conv.':>9s} {'unconv.':>7s} {'path diff':>9s}  NLPs"]
    for (name, n_fe), r in results.items():
        m = metrics(r)
        ok = sum(s == "Solve_Succeeded" for s in m["status"])
        lines.append(
            f"{name:9s} {n_fe:4d} {m['t_nlp']:9.2f} {min(r['t_nlp']):6.2f}-{max(r['t_nlp']):6.2f} {m['iters']:5d} "
            f"{m['objective']:9.3f} {m['deviation']:9.1e} {m['err_plan']:9.1e} {m['err_sim']:9.1e} "
            f"{m['ref_change']:9.1e} {m['unconverged']:7d} {path_difference(results, (name, n_fe)):9.1e}  "
            f"{ok}/{len(m['status'])}")
    return "\n".join(lines)


def plot_pareto(results, model):
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for name, sweep in N_FE_SWEEP.items():
        points = np.array([[metrics(results[(name, n)])[k] for k in ("t_nlp", "deviation")] for n in sweep])
        ax.loglog(points[:, 0], points[:, 1], lw=1.5, ms=7, mec="white", mew=1.0, **STYLES[name])
        for n, point in zip(sweep, points):
            offset = LABEL_OFFSETS[model].get((name, n), (6, 5))
            ax.annotate(f"{n}", point, xytext=offset, textcoords="offset points", fontsize=8, color="0.25")
    ax.axhline(SUCCESS_TOL, color="0.4", ls="--", lw=1.0)
    ax.annotate("success tolerance", (0.0, SUCCESS_TOL), xycoords=("axes fraction", "data"), xytext=(6, 4),
                textcoords="offset points", ha="left", fontsize=8, color="0.25")
    ax.set_xlabel(r"solver time $t_\mathrm{NLP}$ [s]")
    ax.set_ylabel("open-loop deviation")
    ax.grid(which="major", color="0.9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, title=r"labels: $N_\mathrm{FE}$", title_fontsize=8)
    fig.tight_layout()
    return fig


def example(model="pds", plot=True):
    results = load_results(model)
    print("\n" + summary_table(results))
    if plot:
        fig = plot_pareto(results, model)
        for suffix in ("pdf", "png"):
            fig.savefig(OUT_DIR / f"peg_in_hole_pareto{_suffix(model)}.{suffix}", dpi=200)
        plt.show()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", choices=MODULES, default="pds")
    example(parser.parse_args().model)
