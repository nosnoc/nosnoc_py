import pickle
from pathlib import Path

import numpy as np

import peg_in_hole_robustness as rb
import peg_in_hole_solver_comparison as sc
from peg_in_hole_2d_cls import N_STAGES

OUT_DIR = Path(__file__).parent
CROSS_COMP = {
    "preprint_ma27": "FE--FE",
    "preprint_ma27_stage_stage": "stage--stage",
}
FESD_N_S = {"off": 1, "on": 2}


def _sci(x):
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"${mantissa}\\cdot 10^{{{int(exponent)}}}$"


def statistics(names, sources):
    rows = []
    for name in names:
        model, fesd = name.split(", FESD ")
        for tag, label in sources.items():
            with open(OUT_DIR / f"peg_in_hole_robustness_results_{tag}.pkl", "rb") as f:
                runs = [r for (k, n), r in pickle.load(f).items() if n == name]
            reached = [rb._final_error(r) < rb.TOL_ERR and np.min(r["gap"]) > rb.TOL_GAP for r in runs]
            rows.append(dict(
                model=model, fesd=fesd, n_s=FESD_N_S[fesd], n_fe=len(runs[0]["h"]) // N_STAGES,
                n_w=runs[0]["n_w"], n_comp=runs[0]["n_comp"], label=label,
                solves=len(runs[0]["homotopy"]),
                iters=np.median([sum(sum(s["iter"]) for s in r["homotopy"]) for r in runs]),
                t_median=np.median([r["t_total"] for r in runs]),
                t_mean=np.mean([r["t_total"] for r in runs]),
                success=f"{sum(reached)}/{len(runs)}",
                err=np.median([rb._final_error(r) for r in runs]),
                obj=np.median([r["objective"] for r in runs]),
            ))
    return rows


def latex_table(rows, caption, label, column, group):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{" + caption + r" Iterations, wall time $\tilde t$, objective and final error are medians "
        r"over the " + f"{len(rb.initial_poses())}" + r" initial poses, $\bar t$ is the mean wall time. Success "
        r"means $\|q(T)-q_\mathrm{ref}\| < 10^{-2}$ without penetration.}",
        r"\label{" + label + "}",
        r"\small",
        r"\begin{tabular}{llrrrrlrrrrcrc}",
        r"\toprule",
        r"Model & FESD & $n_s$ & $N \times N_\mathrm{FE}$ & $n_w$ & $n_\mathrm{comp}$ & " + column + r" & Solves & "
        r"Iter. & $\tilde t$ [s] & $\bar t$ [s] & Success & Objective & $\|q(T)-q_\mathrm{ref}\|$ \\",
        r"\midrule",
    ]
    for k, r in enumerate(rows):
        if k > 0 and k % group == 0:
            lines.append(r"\addlinespace")
        lines.append(
            f"{r['model']} & {r['fesd']} & {r['n_s']} & ${N_STAGES} \\times {r['n_fe']}$ & {r['n_w']} & "
            f"{r['n_comp']} & {r['label']} & {r['solves']} & {r['iters']:.0f} & {r['t_median']:.1f} & "
            f"{r['t_mean']:.1f} & {r['success']} & {r['obj']:.3f} & {_sci(r['err'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def markdown_table(rows, column):
    lines = [f"| model | FESD | n_s | N x N_FE | n_w | n_comp | {column} | solves | iter. | median t [s] | mean t [s] | success | median obj. | median error |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['fesd']} | {r['n_s']} | {N_STAGES} x {r['n_fe']} | {r['n_w']} | {r['n_comp']} | "
                     f"{r['label']} | {r['solves']} | {r['iters']:.0f} | {r['t_median']:.1f} | {r['t_mean']:.1f} | "
                     f"{r['success']} | {r['obj']:.3f} | {r['err']:.2e} |")
    return "\n".join(lines)


def solver_statistics():
    results = {}
    for solver in sc.SOLVERS:
        with open(sc.cache(solver), "rb") as f:
            results[solver] = pickle.load(f)
    rows = []
    for name in rb.MAIN:
        model, fesd = name.split(", FESD ")
        for solver, label in sc.SOLVERS.items():
            runs = [r for (k, n), r in results[solver].items() if n == name]
            t = [r["t_solve"] for r in runs]
            reached = [rb._final_error(r) < rb.TOL_ERR and np.min(r["gap"]) > rb.TOL_GAP for r in runs]
            rows.append(dict(
                model=model, fesd=fesd, n_fe=sc.N_FE[fesd], n_w=runs[0]["n_w"], n_comp=runs[0]["n_comp"], label=label,
                iters=np.median([sum(sum(s["iter"]) for s in r["homotopy"]) for r in runs]),
                t_median=np.median(t), t_mean=np.mean(t), success=f"{sum(reached)}/{len(runs)}"))
    return rows


def solver_table():
    rows = solver_statistics()
    lines = [
        r"\begin{table}[tbp]",
        r"  \centering",
        r"  \caption{CLS and PDS solved with IPOPT and CCOpt. Iterations and solve time $\tilde t$ are medians over the "
        f"{len(rb.initial_poses())}" + r" initial poses, $\bar t$ is the mean solve time; both only count the time spent in "
        r"the solver calls, without the construction of the problem. FESD off: implicit Euler ($n_{\mathrm{s}} = 1$) with "
        f"$N_{{\\mathrm{{FE}}}} = {sc.N_FE['off']}$, FESD on: $n_{{\\mathrm{{s}}}} = 2$ with "
        f"$N_{{\\mathrm{{FE}}}} = {sc.N_FE['on']}$, so that both use the same number of stage points. "
        r"$n_w$: number of variables, $n_{\mathrm{comp}}$: number of complementarity pairs.}",
        r"  \label{tab:peg_in_hole_solver_comparison}",
        r"  \ra{1.2}",
        r"  \small",
        r"  \begin{tabular}{@{}llrrrlrrrc@{}}",
        r"    \toprule",
        r"    Model & FESD & $N_{\mathrm{FE}}$ & $n_w$ & $n_{\mathrm{comp}}$ & Solver & Iter. & $\tilde t$ [s] & "
        r"$\bar t$ [s] & Success \\",
        r"    \midrule",
    ]
    for k, r in enumerate(rows):
        first = k % len(sc.SOLVERS) == 0
        if first and k > 0:
            lines.append(r"    \addlinespace")
        head = f"{r['model']} & {r['fesd']} & {r['n_fe']} & {r['n_w']} & {r['n_comp']}" if first else "& & & &"
        lines.append(f"    {head} & {r['label']} & {r['iters']:.0f} & {r['t_median']:.1f} & {r['t_mean']:.1f} & "
                     f"{r['success']} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    tex = "\n".join(lines)
    (OUT_DIR / "peg_in_hole_solver_comparison_table.tex").write_text(tex + "\n")
    return tex


def cross_comp_table():
    rows = statistics(["CLS, FESD on", "PDS, FESD on"], CROSS_COMP)
    tex = latex_table(rows, "Planar peg-in-hole OCP with FESD, solved with IPOPT and the preprint homotopy: "
                            "FE--FE compared to stage--stage cross complementarity.",
                      "tab:peg_in_hole_cross_comp_comparison", "Cross comp.", len(CROSS_COMP))
    (OUT_DIR / "peg_in_hole_cross_comp_table.tex").write_text(tex + "\n")
    return markdown_table(rows, "cross comp.")


if __name__ == "__main__":
    print(solver_table())
    print()
    print(cross_comp_table())
