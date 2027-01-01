import pickle
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import nosnoc
import peg_in_hole_2d_cls as cls
import peg_in_hole_pds as pds
from peg_in_hole_2d_cls import T, N_STAGES, TAUS, PREPRINT_TAU_1, Q0, Q_REF

OUT_DIR = Path(__file__).parent
CACHE = OUT_DIR / "peg_in_hole_resimulation_pds_results.pkl"
RERUN = False

# comparison cache tag -> (growth distance formulation, final tau of its homotopy)
SOURCES = {
    "tau_sigma_mumps": dict(relaxed_lp=True, tau=TAUS[-1]),
    "preprint_ma27": dict(relaxed_lp=False, tau=PREPRINT_TAU_1*0.5**4),
}
APPROACHES = ["PDS, FESD off", "PDS, FESD on"]

SUBSTEPS = (8, 16)
N_FE_SIM = 2
N_S_SIM = 3


def simulate(u, relaxed_lp, tau, substeps):
    model, gd = pds.peg_in_hole_model(relaxed_lp=relaxed_lp, tau0=tau)
    opts = nosnoc.Options(N_stages=1, N_finite_elements=N_FE_SIM, n_s=N_S_SIM, T=T/N_STAGES/substeps,
                          rk_scheme=nosnoc.RKScheme.RADAU_IIA, use_fesd=True,
                          cross_comp_mode=nosnoc.CrossComplementarityMode.STAGE_STAGE,
                          step_equilibration=nosnoc.StepEquilibrationMode.HEURISTIC_MEAN)
    int_opts = nosnoc.FESDIntegratorOptions(N_sim=N_STAGES*substeps, T_sim=T,
                                            solver_opts=cls.get_solver_options(), print_level=0)
    integrator = nosnoc.Integrator(model, opts, int_opts)
    t, x, *_ = integrator.simulate(Q0, u=np.repeat(u, substeps, axis=0))
    t, x = np.asarray(t), np.asarray(x)
    t_stages = np.linspace(0, T, N_STAGES + 1)
    idx = [int(np.argmin(np.abs(t - tk))) for tk in t_stages]
    return t, x, x[idx]


def _stage_states(r):
    """OCP states at the control stage boundaries, the last finite element of every stage ends there."""
    n_fe = (r["x"].shape[0] - 1)//N_STAGES
    return r["x"][::n_fe]


def run_all():
    results = {}
    for tag, src in SOURCES.items():
        with open(OUT_DIR / f"peg_in_hole_comparison_results_{tag}.pkl", "rb") as f:
            comparison = pickle.load(f)
        for name in APPROACHES:
            r = comparison[name]
            x_ocp = _stage_states(r)
            sims = {}
            for substeps in SUBSTEPS:
                print(f"===== {tag}, {name}, {substeps} integrator steps per stage =====", flush=True)
                t0 = time.time()
                t, x, x_stages = simulate(r["u"], src["relaxed_lp"], src["tau"], substeps)
                sims[substeps] = dict(t=t, x=x, x_stages=x_stages, t_wall=time.time() - t0)
            results[(tag, name)] = dict(x_ocp=x_ocp, u=r["u"], sims=sims)
            with open(CACHE, "wb") as f:
                pickle.dump(results, f)
    return results


def load_results():
    if RERUN or not CACHE.exists():
        return run_all()
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def summary_table(results):
    fine, finer = SUBSTEPS
    header = (f"{'source':16s} {'approach':14s} {'|q_T-q_ref| OCP':>16s} {'|q_T-q_ref| sim':>16s} "
              f"{'max |q_OCP-q_sim|':>18s} {'|q_OCP-q_sim| at T':>19s} {'sim ref error':>14s} {'sim [s]':>8s}")
    lines = [header, "-"*len(header)]
    for (tag, name), r in results.items():
        q_ocp = r["x_ocp"][:, :3]
        q_sim = r["sims"][finer]["x_stages"][:, :3]
        dev = np.linalg.norm(q_ocp - q_sim, axis=1)
        ref_err = np.max(np.linalg.norm(r["sims"][fine]["x_stages"][:, :3] - q_sim, axis=1))
        lines.append(
            f"{tag:16s} {name:14s} {np.linalg.norm(q_ocp[-1] - Q_REF):16.2e} {np.linalg.norm(q_sim[-1] - Q_REF):16.2e} "
            f"{dev.max():18.2e} {dev[-1]:19.2e} {ref_err:14.2e} {r['sims'][finer]['t_wall']:8.1f}")
    return "\n".join(lines)


def plot_deviation(results):
    finer = SUBSTEPS[-1]
    t_stages = np.linspace(0, T, N_STAGES + 1)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    styles = {"PDS, FESD off": "-", "PDS, FESD on": "--"}
    colors = {tag: f"C{k}" for k, tag in enumerate(SOURCES)}
    for (tag, name), r in results.items():
        q_sim = r["sims"][finer]["x_stages"][:, :3]
        dev = np.linalg.norm(r["x_ocp"][:, :3] - q_sim, axis=1)
        axs[0].semilogy(t_stages, np.maximum(dev, 1e-12), styles[name], color=colors[tag], label=f"{tag}, {name}")
        axs[1].plot(r["sims"][finer]["x"][:, 0], r["sims"][finer]["x"][:, 1], styles[name], color=colors[tag],
                    label=f"{tag}, {name} (sim)")
        axs[1].plot(r["x_ocp"][:, 0], r["x_ocp"][:, 1], ".", color=colors[tag], ms=3)
    axs[0].set_xlabel("$t$")
    axs[0].set_title(r"$\|q_{OCP}(t_k) - q_{sim}(t_k)\|$ at the control stage boundaries")
    axs[1].plot(*Q_REF[:2], "k*", ms=10)
    axs[1].set_title("re-simulated paths (dots: OCP stage boundaries)")
    axs[1].set_aspect("equal")
    for ax in axs:
        ax.grid(which="both", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def example(plot=True):
    results = load_results()
    print("\n" + summary_table(results))
    if plot:
        plot_deviation(results).savefig(OUT_DIR / "peg_in_hole_resimulation_pds.png", dpi=150)
        plt.show()
    return results


if __name__ == "__main__":
    example()
