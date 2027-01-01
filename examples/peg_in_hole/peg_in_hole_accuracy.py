import pickle
from pathlib import Path

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

import peg_in_hole_2d_cls as cls
from peg_in_hole_2d_cls import T, N_STAGES, TAUS, PREPRINT_TAU_1, Q0, ENV_NAMES

OUT_DIR = Path(__file__).parent
CACHE = OUT_DIR / "peg_in_hole_accuracy_results.pkl"
RERUN = False

M_INV = np.diag(1/np.array([1.0, 1.0, (1.0**2 + 2.0**2)/12]))
FORCE_DISPLACEMENT_TOL = 1e-4
SAMPLES_PER_FE = 20
SAMPLES_OPEN_LOOP = 2400

# label -> (results cache, entry key or None for a comparison cache, growth distance formulation, final tau)
SOURCES = {
    "tau/sigma, FE-FE": ("peg_in_hole_comparison_results_tau_sigma_mumps.pkl", None, True, TAUS[-1]),
    "preprint, FE-FE": ("peg_in_hole_comparison_results_preprint_ma27.pkl", None, False, PREPRINT_TAU_1*0.5**4),
    "preprint, stage-stage": ("peg_in_hole_robustness_results_preprint_ma27_stage_stage.pkl", 0, False,
                              PREPRINT_TAU_1*0.5**4),
}
APPROACHES = ["CLS, FESD off", "CLS, FESD on", "PDS, FESD off", "PDS, FESD on"]


def gap_function(relaxed_lp, tau):
    _, gd = cls.peg_in_hole_model(relaxed_lp=relaxed_lp, tau0=tau)
    f_c = ca.Function("f_c", [gd.z], [gd.f_c])
    return lambda q: np.ravel(f_c(gd.initial_guess(q, tau)))


def free_motion(x, u, s, is_cls):
    """Exact contact free motion over a duration s from state x under the constant control u."""
    q = x[:3]
    if is_cls:
        v = x[3:6]
        return np.concatenate([q + v*s + 0.5*(M_INV@u)*s**2, v + (M_INV@u)*s])
    return q + u*s


def open_loop(u, is_cls, t):
    """Exact contact free trajectory from the initial state at the times t."""
    h = T/N_STAGES
    x = np.concatenate([Q0, np.zeros(3)]) if is_cls else np.array(Q0, dtype=float)
    stage_starts = [x]
    for k in range(N_STAGES):
        x = free_motion(x, u[k], h, is_cls)
        stage_starts.append(x)
    k = np.minimum((t/h).astype(int), N_STAGES - 1)
    return np.array([free_motion(stage_starts[kk], u[kk], tk - kk*h, is_cls) for kk, tk in zip(k, t)])


def _contact_per_fe(r, is_cls):
    """Finite elements in which the OCP's contact forces or impulses can move the peg by more than the tolerance."""
    h = np.diff(r["t_fe"])
    n_s = len(r["t_colloc"])//len(h)
    force = np.abs(r["lambda"]).reshape(len(h), n_s, -1).max(axis=(1, 2))
    if not is_cls:
        return h*force > FORCE_DISPLACEMENT_TOL
    displacement = 0.5*h**2*M_INV.max()*force
    if "Lambda" in r:
        displacement += h*M_INV.max()*np.abs(r["Lambda"]).max(axis=1)
    return displacement > FORCE_DISPLACEMENT_TOL


def analyse(r, is_cls, gap):
    t_fe, x_ocp, u = r["t_fe"], np.asarray(r["x"]), r["u"]
    n_fe = (len(t_fe) - 1)//N_STAGES
    in_contact = _contact_per_fe(r, is_cls)

    penetration = (np.inf, None, None)
    t_gap, gap_path = [], []
    for j in range(len(t_fe) - 1):
        if in_contact[j]:
            continue
        for s in np.linspace(0, t_fe[j+1] - t_fe[j], SAMPLES_PER_FE + 1):
            g = gap(free_motion(x_ocp[j], u[j//n_fe], s, is_cls)[:3])
            t_gap.append(t_fe[j] + s)
            gap_path.append(g.min())
            if g.min() < penetration[0]:
                penetration = (g.min(), t_fe[j] + s, ENV_NAMES[int(np.argmin(g))])

    t_fine = np.linspace(0, T, SAMPLES_OPEN_LOOP + 1)
    x_true = open_loop(u, is_cls, t_fine)
    t_true_contact, obstacle = T, None
    for tk, xk in zip(t_fine, x_true):
        g = gap(xk[:3])
        if g.min() <= 0:
            t_true_contact, obstacle = tk, ENV_NAMES[int(np.argmin(g))]
            break
    t_ocp_contact = t_fe[int(np.argmax(in_contact))] if in_contact.any() else T
    t_free = min(t_true_contact, t_ocp_contact)

    valid = t_fe <= t_free + 1e-12
    x_true_fe = open_loop(u, is_cls, t_fe[valid])
    dq = np.linalg.norm(x_ocp[valid, :3] - x_true_fe[:, :3], axis=1)
    dv = np.linalg.norm(x_ocp[valid, 3:6] - x_true_fe[:, 3:6], axis=1) if is_cls else np.full(dq.shape, np.nan)
    return dict(
        penetration=penetration[0], t_penetration=penetration[1], obstacle_penetration=penetration[2],
        t_true_contact=t_true_contact, obstacle_true_contact=obstacle, t_ocp_contact=t_ocp_contact,
        dq_free=dq.max(), dv_free=np.nanmax(dv) if is_cls else np.nan,
        t_dq=t_fe[valid], dq=dq, t_gap=np.array(t_gap), gap_path=np.array(gap_path),
    )


def run_all():
    results = {}
    for label, (path, key, relaxed_lp, tau) in SOURCES.items():
        with open(OUT_DIR / path, "rb") as f:
            cache = pickle.load(f)
        gap = gap_function(relaxed_lp, tau)
        for name in APPROACHES:
            r = cache.get(name) if key is None else cache.get((key, name))
            if r is None or "x" not in r:
                continue
            print(f"===== {label}, {name} =====", flush=True)
            results[(label, name)] = analyse(r, name.startswith("CLS"), gap)
    with open(CACHE, "wb") as f:
        pickle.dump(results, f)
    return results


def load_results():
    if RERUN or not CACHE.exists():
        return run_all()
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def summary_table(results):
    header = (f"{'source':22s} {'approach':14s} {'max penetration':>16s} {'at t':>6s} {'obstacle':>14s} "
              f"{'first true contact':>19s} {'first OCP contact':>18s} {'free flight |dq|':>17s} {'|dv|':>9s}")
    lines = [header, "-"*len(header)]
    for (label, name), m in results.items():
        pen = max(-m["penetration"], 0.0)
        t_pen = f"{m['t_penetration']:.2f}" if m["penetration"] < 0 else "-"
        obstacle = m["obstacle_penetration"] if m["penetration"] < 0 else "-"
        lines.append(
            f"{label:22s} {name:14s} {pen:16.2e} {t_pen:>6s} {obstacle:>14s} "
            f"{m['t_true_contact']:13.2f} ({(m['obstacle_true_contact'] or '-')[:4]}) {m['t_ocp_contact']:18.2f} "
            f"{m['dq_free']:17.2e} {m['dv_free']:9.2e}")
    return "\n".join(lines)


def plot_accuracy(results):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    styles = {"CLS, FESD off": ("C0", "-"), "CLS, FESD on": ("C1", "-"), "PDS, FESD off": ("C2", "--"),
              "PDS, FESD on": ("C3", "--")}
    source = "preprint, FE-FE"
    for (label, name), m in results.items():
        if label != source:
            continue
        color, ls = styles[name]
        axs[0].semilogy(m["t_dq"], np.maximum(m["dq"], 1e-12), ls, color=color, label=name)
        axs[1].plot(m["t_gap"], m["gap_path"], ".", ms=1.5, color=color, label=name)
    axs[0].set_title(r"free flight error $\|q_{OCP}(t_k) - q_{exact}(t_k)\|$ " + f"({source})")
    axs[1].axhline(0.0, color="k", lw=0.8)
    axs[1].set_ylim(-0.01, 0.05)
    axs[1].set_title(f"gap along the exact path in contact free elements ({source})")
    for ax in axs:
        ax.set_xlabel("$t$")
        ax.grid(which="both", alpha=0.4)
        ax.legend(fontsize=8, markerscale=6)
    fig.tight_layout()
    return fig


def example(plot=True):
    results = load_results()
    print("\n" + summary_table(results))
    if plot:
        plot_accuracy(results).savefig(OUT_DIR / "peg_in_hole_accuracy.png", dpi=150)
        plt.show()
    return results


if __name__ == "__main__":
    example()
