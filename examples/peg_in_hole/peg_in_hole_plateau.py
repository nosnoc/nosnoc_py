"""Error sources of the FESD plans in the Pareto plot: final relaxation sigma and corner cutting at the first contact."""
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import peg_in_hole_2d_cls as cls
import peg_in_hole_comparison as cmp
import peg_in_hole_pareto as pareto
import peg_in_hole_pds as pds
import peg_in_hole_validation as val
from peg_in_hole_2d_cls import ENVIRONMENT, Q0
from peg_in_hole_time_stepping import TAU_FINAL, SmoothedGap, simulate

RERUN = False
N_FES = (2, 4, 8)
SIGMA_5 = 1.25e-3*0.5**4
SIGMA_FACTORS = (1.0, 0.1, 0.01)
STEPS = 1024
N_SAMPLES = 31

CACHE = Path(__file__).with_name("peg_in_hole_plateau_results.pkl")


def penetration(r):
    """Smallest gap along the plan, linearly interpolated between the finite element boundaries."""
    gaps = [SmoothedGap(P, rho, TAU_FINAL) for P, rho in ENVIRONMENT]
    return min(gap(x0 + s*(x1 - x0))[0]
               for x0, x1 in zip(r["x"][:-1], r["x"][1:]) for s in np.linspace(0, 1, N_SAMPLES) for gap in gaps)


def sigma_sweep(n_fe):
    """Continue the homotopy with fixed tau and smaller sigma, re-simulate every plan open loop."""
    cls.LINEAR_SOLVER = pareto.LINEAR_SOLVER
    solver, gd = pds.solve_ocp(pareto._options("FESD on", n_fe), preprint=True)
    results = {}
    for factor in SIGMA_FACTORS:
        if factor < 1.0:
            solver.warmstart(duals=True)
            solver.solver_opts.sigma_0 = solver.solver_opts.sigma_N = factor*SIGMA_5
            solver.solve()
        r = cmp._extract(solver, gd, False, None)
        q_sim = simulate(Q0, r["u"], False, STEPS)[0][:, :3]
        results[factor] = dict(
            status=solver.dtp.solver.stats["nlp_stats"][-1]["return_status"],
            deviation=np.linalg.norm(val._stage_states(r) - q_sim, axis=1).max(),
            min_gap=penetration(r),
        )
    return results


def load_results():
    if CACHE.exists() and not RERUN:
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    with ProcessPoolExecutor(len(N_FES)) as pool:
        results = dict(zip(N_FES, pool.map(sigma_sweep, N_FES)))
    with open(CACHE, "wb") as f:
        pickle.dump(results, f)
    return results


def example():
    print(f"{'N_FE':>4s} {'sigma':>9s} {'open loop':>10s} {'min gap':>10s}  status")
    for n_fe, sweep in load_results().items():
        for factor, m in sweep.items():
            print(f"{n_fe:4d} {factor*SIGMA_5:9.1e} {m['deviation']:10.2e} {m['min_gap']:10.2e}  {m['status']}")


if __name__ == "__main__":
    example()
