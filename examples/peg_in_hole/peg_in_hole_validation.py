import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import nosnoc
import peg_in_hole_2d_cls as cls
import peg_in_hole_pds as pds
import peg_in_hole_obstacles as obs
from peg_in_hole_comparison import MAIN, COLORS
from peg_in_hole_2d_cls import T, N_STAGES, PREPRINT_TAU_1, Q0, Q_REF, ENVIRONMENT

RERUN = False
LINEAR_SOLVER = "ma27"  # "ma27" requires the activated env_ccopt

OUT_DIR = Path(__file__).parent
CACHE = OUT_DIR / "peg_in_hole_validation_results.pkl"

SCENARIOS = {
    "basic": dict(cache="peg_in_hole_comparison_results_preprint_ma27.pkl", environment=ENVIRONMENT, q0=Q0, T=T),
    "obstacles": dict(cache="peg_in_hole_obstacles_results_preprint_ma27.pkl", environment=obs.ENVIRONMENT_OBS,
                      q0=obs.Q0_OBS, T=obs.T_OBS),
}
TAU_FINAL = PREPRINT_TAU_1*0.5**4
SUBSTEPS_LOCAL = (8, 16)
SUBSTEPS_GLOBAL = 16
N_FE_SIM = 2
N_S_SIM = 3
DIVERGENCE_TOL = 1e-2


def make_integrator(is_cls, scenario, substeps, n_stages):
    module = cls if is_cls else pds
    model, _ = module.peg_in_hole_model(relaxed_lp=False, tau0=TAU_FINAL, environment=scenario["environment"],
                                        q0=scenario["q0"])
    h_stage = scenario["T"]/N_STAGES
    opts = module.get_default_options(N_stages=1, N_finite_elements=N_FE_SIM, n_s=N_S_SIM, use_fesd=True,
                                      cross_comp_mode=nosnoc.CrossComplementarityMode.STAGE_STAGE,
                                      T=h_stage/substeps)
    int_opts = nosnoc.FESDIntegratorOptions(N_sim=n_stages*substeps, T_sim=n_stages*h_stage,
                                            solver_opts=cls.get_solver_options(), print_level=0)
    return nosnoc.Integrator(model, opts, int_opts)


def _simulate(integrator, x0, u, substeps):
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        t, x, *_ = integrator.simulate(np.asarray(x0, dtype=float), u=np.repeat(u, substeps, axis=0))
    unconverged = sum(not s["converged"] for s in integrator.plugin.stats)
    return np.asarray(t), np.asarray(x), unconverged


def _stage_states(r):
    n_fe = (r["x"].shape[0] - 1)//N_STAGES
    return r["x"][::n_fe]


def _stage_indices(t, t_end):
    """First, i.e. pre impact, entry at every control stage boundary (CLS grids repeat impact times)."""
    idx = []
    for tk in np.linspace(0, t_end, N_STAGES + 1):
        hits = np.flatnonzero(np.abs(t - tk) < 1e-8)
        idx.append(int(hits[0]) if hits.size else int(np.argmin(np.abs(t - tk))))
    return idx


def local_errors(r, is_cls, scenario, substeps):
    """Fine integration of every control stage started from the OCP state at its beginning."""
    integrator = make_integrator(is_cls, scenario, substeps, n_stages=1)
    x_ocp = _stage_states(r)
    x_end, unconverged = [], 0
    for k in range(N_STAGES):
        _, x, n_bad = _simulate(integrator, x_ocp[k], r["u"][k:k+1], substeps)
        x_end.append(x[-1])
        unconverged += n_bad
    return np.array(x_end), unconverged


def open_loop(r, is_cls, scenario, substeps):
    integrator = make_integrator(is_cls, scenario, substeps, n_stages=N_STAGES)
    x0 = np.concatenate([scenario["q0"], np.zeros(3)]) if is_cls else scenario["q0"]
    t, x, unconverged = _simulate(integrator, x0, r["u"], substeps)
    return x[_stage_indices(t, scenario["T"])], unconverged


def run_all():
    cls.LINEAR_SOLVER = LINEAR_SOLVER
    results = {}
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            results = pickle.load(f)
    for scenario_name, scenario in SCENARIOS.items():
        with open(OUT_DIR / scenario["cache"], "rb") as f:
            ocp_results = pickle.load(f)
        for name in MAIN:
            if (scenario_name, name) in results:
                continue
            is_cls = name.startswith("CLS")
            r = ocp_results[name]
            out = dict(x_ocp=_stage_states(r), local={}, unconverged_local={})
            t0 = time.time()
            for substeps in SUBSTEPS_LOCAL:
                print(f"===== {scenario_name}, {name}: local, {substeps} steps per stage =====", flush=True)
                out["local"][substeps], out["unconverged_local"][substeps] = local_errors(r, is_cls, scenario, substeps)
            print(f"===== {scenario_name}, {name}: open loop, {SUBSTEPS_GLOBAL} steps per stage =====", flush=True)
            out["global"], out["unconverged_global"] = open_loop(r, is_cls, scenario, SUBSTEPS_GLOBAL)
            out["t_wall"] = time.time() - t0
            results[(scenario_name, name)] = out
            with open(CACHE, "wb") as f:
                pickle.dump(results, f)
    return results


def load_results():
    if RERUN or not CACHE.exists() or len(pickle.load(open(CACHE, "rb"))) < len(SCENARIOS)*len(MAIN):
        return run_all()
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def metrics(out, scenario):
    fine = out["local"][SUBSTEPS_LOCAL[-1]]
    coarse = out["local"][SUBSTEPS_LOCAL[0]]
    x_ocp = out["x_ocp"]
    dq_local = np.linalg.norm(x_ocp[1:, :3] - fine[:, :3], axis=1)
    dq_global = np.linalg.norm(x_ocp[:, :3] - out["global"][:, :3], axis=1)
    diverged = np.flatnonzero(dq_global > DIVERGENCE_TOL)
    t_stages = np.linspace(0, scenario["T"], N_STAGES + 1)
    m = dict(
        dq_local=dq_local,
        dq_global=dq_global,
        local_max=dq_local.max(),
        local_median=np.median(dq_local),
        local_sum=dq_local.sum(),
        local_ref=np.max(np.linalg.norm(coarse[:, :3] - fine[:, :3], axis=1)),
        global_max=dq_global.max(),
        t_diverge=t_stages[diverged[0]] if diverged.size else np.nan,
        err_ocp=np.linalg.norm(x_ocp[-1, :3] - Q_REF),
        err_sim=np.linalg.norm(out["global"][-1, :3] - Q_REF),
        unconverged=sum(out["unconverged_local"].values()) + out["unconverged_global"],
    )
    if x_ocp.shape[1] >= 6 and fine.shape[1] >= 6:
        m["dv_local_max"] = np.max(np.linalg.norm(x_ocp[1:, 3:6] - fine[:, 3:6], axis=1))
    return m


def summary_table(results):
    header = (f"{'scenario':10s} {'approach':14s} {'local max':>10s} {'local med':>10s} {'sum local':>10s} "
              f"{'local ref':>10s} {'dv local':>9s} {'open loop max':>14s} {'t_div':>6s} {'|q_T-q_ref| OCP':>16s} "
              f"{'|q_T-q_ref| sim':>16s} {'unconv.':>8s}")
    lines = [header, "-"*len(header)]
    for (scenario_name, name), out in results.items():
        m = metrics(out, SCENARIOS[scenario_name])
        dv = f"{m['dv_local_max']:9.2e}" if "dv_local_max" in m else f"{'-':>9s}"
        t_div = f"{m['t_diverge']:6.2f}" if np.isfinite(m["t_diverge"]) else f"{'-':>6s}"
        lines.append(
            f"{scenario_name:10s} {name:14s} {m['local_max']:10.2e} {m['local_median']:10.2e} {m['local_sum']:10.2e} "
            f"{m['local_ref']:10.2e} {dv} {m['global_max']:14.2e} {t_div} {m['err_ocp']:16.2e} {m['err_sim']:16.2e} "
            f"{m['unconverged']:8d}")
    return "\n".join(lines)


def plot_validation(results):
    fig, axs = plt.subplots(2, len(SCENARIOS), figsize=(7*len(SCENARIOS), 8), sharex="col", squeeze=False)
    for col, (scenario_name, scenario) in enumerate(SCENARIOS.items()):
        t_stages = np.linspace(0, scenario["T"], N_STAGES + 1)
        for name in MAIN:
            if (scenario_name, name) not in results:
                continue
            m = metrics(results[(scenario_name, name)], scenario)
            ls = "-" if name.startswith("CLS") else "--"
            axs[0, col].semilogy(t_stages[1:], np.maximum(m["dq_local"], 1e-12), ls, marker=".", ms=3,
                                 color=COLORS[name], label=name)
            axs[1, col].semilogy(t_stages, np.maximum(m["dq_global"], 1e-12), ls, color=COLORS[name], label=name)
        axs[0, col].set_title(f"{scenario_name}: local error per stage "
                              r"$\|q_{OCP}(t_{k+1}) - \Phi_{fine}(x_{OCP}(t_k), u_k)\|$")
        axs[1, col].axhline(DIVERGENCE_TOL, color="k", ls=":", lw=0.8)
        axs[1, col].set_title(f"{scenario_name}: open loop deviation " r"$\|q_{OCP}(t_k) - q_{sim}(t_k)\|$")
        axs[1, col].set_xlabel("$t$")
        for ax in axs[:, col]:
            ax.grid(which="both", alpha=0.4)
            ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def example(plot=True):
    results = load_results()
    print("\n" + summary_table(results))
    if plot:
        plot_validation(results).savefig(OUT_DIR / "peg_in_hole_validation.png", dpi=150)
        plt.show()
    return results


if __name__ == "__main__":
    example()
