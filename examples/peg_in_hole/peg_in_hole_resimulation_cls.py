import pickle
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt

import nosnoc
import peg_in_hole_2d_cls as cls
from peg_in_hole_2d_cls import T, N_STAGES, Q0, Q_REF
from peg_in_hole_resimulation_pds import OUT_DIR, SOURCES, SUBSTEPS, N_FE_SIM, N_S_SIM, _stage_states

CACHE = OUT_DIR / "peg_in_hole_resimulation_cls_results.pkl"
RERUN = False
APPROACHES = ["CLS, FESD off", "CLS, FESD on"]


def _stage_indices(t):
    """First, i.e. pre impact, entry at every control stage boundary of a CLS time grid with repeated impact times."""
    idx = []
    for tk in np.linspace(0, T, N_STAGES + 1):
        hits = np.flatnonzero(np.abs(t - tk) < 1e-8)
        idx.append(int(hits[0]) if hits.size else int(np.argmin(np.abs(t - tk))))
    return idx


def simulate(u, relaxed_lp, tau, substeps):
    model, gd = cls.peg_in_hole_model(relaxed_lp=relaxed_lp, tau0=tau)
    opts = cls.get_default_options(N_stages=1, N_finite_elements=N_FE_SIM, n_s=N_S_SIM, use_fesd=True,
                                   cross_comp_mode=nosnoc.CrossComplementarityMode.STAGE_STAGE,
                                   T=T/N_STAGES/substeps)
    int_opts = nosnoc.FESDIntegratorOptions(N_sim=N_STAGES*substeps, T_sim=T,
                                            solver_opts=cls.get_solver_options(), print_level=0)
    integrator = nosnoc.Integrator(model, opts, int_opts)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t, x, *_ = integrator.simulate(np.concatenate([Q0, np.zeros(3)]), u=np.repeat(u, substeps, axis=0))
    failed_first = sum("did not converge" in str(w.message) for w in caught)
    unconverged = sum(not s["converged"] for s in integrator.plugin.stats)
    t, x = np.asarray(t), np.asarray(x)
    return dict(t=t, x=x, x_stages=x[_stage_indices(t)], failed_first=failed_first, unconverged=unconverged)


def run_all():
    results = {}
    for tag, src in SOURCES.items():
        with open(OUT_DIR / f"peg_in_hole_comparison_results_{tag}.pkl", "rb") as f:
            comparison = pickle.load(f)
        for name in APPROACHES:
            r = comparison[name]
            sims = {}
            for substeps in SUBSTEPS:
                print(f"===== {tag}, {name}, {substeps} integrator steps per stage =====", flush=True)
                t0 = time.time()
                sims[substeps] = simulate(r["u"], src["relaxed_lp"], src["tau"], substeps)
                sims[substeps]["t_wall"] = time.time() - t0
            results[(tag, name)] = dict(x_ocp=_stage_states(r), u=r["u"], sims=sims)
            with open(CACHE, "wb") as f:
                pickle.dump(results, f)
    return results


def load_results():
    if RERUN or not CACHE.exists():
        return run_all()
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def metrics(r):
    fine, finer = SUBSTEPS
    sim = r["sims"][finer]
    dq = np.linalg.norm(r["x_ocp"][:, :3] - sim["x_stages"][:, :3], axis=1)
    dv = np.linalg.norm(r["x_ocp"][:, 3:6] - sim["x_stages"][:, 3:6], axis=1)
    return dict(
        err_ocp=np.linalg.norm(r["x_ocp"][-1, :3] - Q_REF),
        err_sim=np.linalg.norm(sim["x_stages"][-1, :3] - Q_REF),
        dq_max=dq.max(), dq_T=dq[-1], dv_max=dv.max(), dv_T=dv[-1],
        ref_err=np.max(np.linalg.norm(r["sims"][fine]["x_stages"][:, :3] - sim["x_stages"][:, :3], axis=1)),
        unconverged=sum(s["unconverged"] for s in r["sims"].values()),
        failed_first=sum(s["failed_first"] for s in r["sims"].values()),
        t_wall=sim["t_wall"],
    )


def summary_table(results):
    header = (f"{'source':16s} {'approach':14s} {'|q_T-q_ref| OCP':>16s} {'|q_T-q_ref| sim':>16s} "
              f"{'max |dq|':>9s} {'|dq| at T':>10s} {'max |dv|':>9s} {'|dv| at T':>10s} {'ref error':>10s} "
              f"{'unconv.':>8s} {'retried':>8s} {'sim [s]':>8s}")
    lines = [header, "-"*len(header)]
    for (tag, name), r in results.items():
        m = metrics(r)
        lines.append(
            f"{tag:16s} {name:14s} {m['err_ocp']:16.2e} {m['err_sim']:16.2e} {m['dq_max']:9.2e} {m['dq_T']:10.2e} "
            f"{m['dv_max']:9.2e} {m['dv_T']:10.2e} {m['ref_err']:10.2e} {m['unconverged']:8d} "
            f"{m['failed_first']:8d} {m['t_wall']:8.1f}")
    return "\n".join(lines)


def plot_deviation(results):
    finer = SUBSTEPS[-1]
    t_stages = np.linspace(0, T, N_STAGES + 1)
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.8))
    styles = {"CLS, FESD off": "-", "CLS, FESD on": "--"}
    colors = {tag: f"C{k}" for k, tag in enumerate(SOURCES)}
    for (tag, name), r in results.items():
        sim = r["sims"][finer]
        dq = np.linalg.norm(r["x_ocp"][:, :3] - sim["x_stages"][:, :3], axis=1)
        dv = np.linalg.norm(r["x_ocp"][:, 3:6] - sim["x_stages"][:, 3:6], axis=1)
        label = f"{tag}, {name}"
        axs[0].semilogy(t_stages, np.maximum(dq, 1e-12), styles[name], color=colors[tag], label=label)
        axs[1].semilogy(t_stages, np.maximum(dv, 1e-12), styles[name], color=colors[tag], label=label)
        axs[2].plot(sim["x"][:, 0], sim["x"][:, 1], styles[name], color=colors[tag], label=f"{label} (sim)")
        axs[2].plot(r["x_ocp"][:, 0], r["x_ocp"][:, 1], ".", color=colors[tag], ms=3)
    axs[0].set_title(r"$\|q_{OCP}(t_k) - q_{sim}(t_k)\|$ at the control stage boundaries")
    axs[1].set_title(r"$\|v_{OCP}(t_k) - v_{sim}(t_k)\|$ (pre impact)")
    axs[2].plot(*Q_REF[:2], "k*", ms=10)
    axs[2].set_title("re-simulated paths (dots: OCP stage boundaries)")
    axs[2].set_aspect("equal")
    for ax in axs[:2]:
        ax.set_xlabel("$t$")
    for ax in axs:
        ax.grid(which="both", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def example(plot=True):
    results = load_results()
    print("\n" + summary_table(results))
    if plot:
        plot_deviation(results).savefig(OUT_DIR / "peg_in_hole_resimulation_cls.png", dpi=150)
        plt.show()
    return results


if __name__ == "__main__":
    example()
