import argparse
import pickle
from pathlib import Path

import casadi as ca
import numpy as np

import nosnoc

import peg_in_hole_2d_cls as cls
import peg_in_hole_comparison as comparison
import peg_in_hole_pds as pds
import peg_in_hole_robustness as rb

SOLVERS = {"ipopt": "IPOPT", "ccopt": "CCOpt"}
N_FE = {"off": 4, "on": 2}  # 160 stage points each: n_s = 1 without and n_s = 2 with FESD
TAUS = tuple(cls.PREPRINT_TAU_1*0.5**k for k in range(5))
TOL = 1e-8
OUT_DIR = Path(__file__).parent


def cache(solver):
    return OUT_DIR / f"peg_in_hole_solver_comparison_results_{solver}.pkl"


def _options(module, fesd, n_fe):
    if fesd == "on":
        return module.get_default_options(use_fesd=True, N_finite_elements=n_fe, n_s=2,
                                          cross_comp_mode=comparison.CROSS_COMP)
    return module.get_default_options(N_finite_elements=n_fe)


def solve(solver, name, q0, n_fe=None):
    model, fesd = name.split(", FESD ")
    n_fe = N_FE[fesd] if n_fe is None else n_fe
    module = cls if model == "CLS" else pds
    comparison.CCOPT = cls.CCOPT = solver == "ccopt"
    cls.LINEAR_SOLVER = "ma27"
    ocp_model, gd = module.peg_in_hole_model(relaxed_lp=True, tau0=TAUS[0], q0=q0)
    solver_opts = cls.get_solver_options()
    if solver == "ccopt":
        solver_opts.madnlp_opts["tol"] = TOL
    else:
        solver_opts.opts_casadi_nlp["ipopt"]["tol"] = TOL
    ocp_solver = nosnoc.OcpSolver(ocp_model, _options(module, fesd, n_fe), solver_opts)
    if solver == "ccopt":
        cls.solve_tau_homotopy(ocp_solver, taus=TAUS)
    else:
        cls.solve_preprint_homotopy(ocp_solver, tau_1=TAUS[0], n_hom=len(TAUS))
    res = comparison._extract(ocp_solver, gd, model == "CLS", None)
    res["t_solve"] = sum(sum(s["t_wall"]) for s in res["homotopy"])
    dtp = ocp_solver.dtp
    comp = ca.Function("comp", [dtp.w.sym, dtp.p.sym], [ca.mmax(ca.fabs(dtp.G.sym*dtp.H.sym))])
    res["comp_res"] = float(comp(dtp.w.res, dtp.p.val))
    res["q0"] = q0
    return res


def run_all(solver):
    results = {}
    if cache(solver).exists():
        with open(cache(solver), "rb") as f:
            results = pickle.load(f)
    solve(solver, "PDS, FESD off", rb.Q0)  # warm-up, not timed
    for k, q0 in enumerate(rb.initial_poses()):
        for name in rb.MAIN:
            if (k, name) in results:
                continue
            results[(k, name)] = r = solve(solver, name, q0)
            print(f"RUN {solver} {k} {name}: {r['t_solve']:.1f} s, n_w = {r['n_w']}, "
                  f"iter = {sum(sum(s['iter']) for s in r['homotopy'])}, error = {rb._final_error(r):.1e}, "
                  f"min gap = {np.min(r['gap']):.1e}, comp = {r['comp_res']:.1e}, converged = {[s['status'][0] for s in r['homotopy']]}", flush=True)
            with open(cache(solver), "wb") as f:
                pickle.dump(results, f)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("solver", choices=SOLVERS)
    run_all(parser.parse_args().solver)
