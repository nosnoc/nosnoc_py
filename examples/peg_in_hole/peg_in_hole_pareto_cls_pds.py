import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import peg_in_hole_robustness as rb
import peg_in_hole_solver_comparison as sc
from peg_in_hole_2d_cls import N_STAGES, Q_REF
from peg_in_hole_time_stepping import simulate

OUT_DIR = Path(__file__).parent
CACHE = OUT_DIR / "peg_in_hole_pareto_cls_pds_results.pkl"
SIM_CACHE = OUT_DIR / "peg_in_hole_pareto_cls_pds_resimulation.pkl"
N_FES = {"off": (2, 4, 8), "on": (1, 2, 4)}
STEPS = (100, 200)
STYLES = {"CLS, FESD off": ("#2a78d6", "o", "--"), "CLS, FESD on": ("#2a78d6", "s", "-"),
          "PDS, FESD off": ("#eb6834", "o", "--"), "PDS, FESD on": ("#eb6834", "s", "-")}


def _load(path):
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def _save(path, results):
    with open(path, "wb") as f:
        pickle.dump(results, f)


def solve_all():
    results = _load(CACHE)
    sc.solve("ipopt", "PDS, FESD off", rb.Q0)  # warm-up, not timed
    for k, q0 in enumerate(rb.initial_poses()):
        for name in rb.MAIN:
            for n_fe in N_FES[name.split("FESD ")[1]]:
                if (k, name, n_fe) in results:
                    continue
                results[k, name, n_fe] = r = sc.solve("ipopt", name, q0, n_fe)
                print(f"RUN {k} {name} N_FE={n_fe}: {r['t_solve']:.1f} s, n_w = {r['n_w']}, error = "
                      f"{rb._final_error(r):.1e}, last = {r['homotopy'][-1]['status'][0]}", flush=True)
                _save(CACHE, results)


def _resimulate(item):
    key, r = item
    x0 = np.r_[r["q0"], np.zeros(3)]
    is_cls = key[1].startswith("CLS")
    return key, {steps: simulate(x0, r["u"], is_cls, steps)[0] for steps in STEPS}


def resimulate_all():
    sims = _load(SIM_CACHE)
    todo = [(key, r) for key, r in _load(CACHE).items() if key not in sims]
    with Pool(4) as pool:
        for key, sim in pool.imap_unordered(_resimulate, todo):
            sims[key] = sim
            _save(SIM_CACHE, sims)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("solve", "resimulate"))
    {"solve": solve_all, "resimulate": resimulate_all}[parser.parse_args().step]()
