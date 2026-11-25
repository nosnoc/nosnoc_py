"""
Save / load the drone OCP solution as a compressed ``.npz``.
"""
from pathlib import Path

import numpy as np

from drone_box_model import DroneBoxConfig, DroneBoxOCPConfig
from drone_box_plot import _lambda_time_grid

import os
import sys

import matplotlib.pyplot as plt

local_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(local_path)
results_path = os.path.join(local_path, "results")

import drone_box_plot as plots

LOCAL_PATH = Path(__file__).resolve().parent
RESULTS_PATH = LOCAL_PATH / "results"
DEFAULT_SOLUTION_PATH = RESULTS_PATH / "drone_ocp_solution.npz"

def save_solution(
    solver,
    x_ref_full,
    cfg: DroneBoxConfig = None,
    ocp_cfg: DroneBoxOCPConfig = None,
    stats=None,
    path=None,
):
    """
    Save the OCP solution for later reload without re-solving.

    Arrays (see ``load_solution``):
      x, u              -- ``solver.get("x")``, ``solver.get("u")``
      t, t_u            -- state and control time grids
      x_full, t_full    -- dense collocation states / times
      t_lambda          -- time grid matching ``lambda_normal`` / ``y_gap``
      lambda_normal, y_gap, Lambda_normal -- contact quantities if present
      x_ref_full        -- reference trajectory used in the cost
      objective, converged, wall_time_total
      discretization / model scalars (N_stages, sampling_time, d, ...)
    """
    cfg = cfg or DroneBoxConfig()
    ocp_cfg = ocp_cfg or DroneBoxOCPConfig()
    path = Path(path) if path is not None else DEFAULT_SOLUTION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "x": np.asarray(solver.get("x"), dtype=float),
        "u": np.asarray(solver.get("u"), dtype=float),
        "t": np.asarray(solver.get_time_grid(), dtype=float),
        "t_u": np.asarray(solver.get_control_grid(), dtype=float),
        "x_full": np.asarray(solver.get_full("x"), dtype=float),
        "t_full": np.asarray(solver.get_time_grid_full(), dtype=float),
        "t_lambda": np.asarray(_lambda_time_grid(solver), dtype=float),
        "x_ref_full": np.asarray(x_ref_full, dtype=float),
        "objective": float(np.asarray(solver.get_objective()).item()),
        "sampling_time": float(ocp_cfg.sampling_time),
        "N_stages": int(ocp_cfg.N_stages),
        "N_FE": int(ocp_cfg.N_finite_elements),
        "n_s": int(ocp_cfg.n_s),
        "max_thrust": float(ocp_cfg.max_thrust),
        "x_init": np.asarray(ocp_cfg.x_init, dtype=float),
        "x_final": np.asarray(ocp_cfg.x_final, dtype=float),
        "v_init": np.asarray(ocp_cfg.v_init, dtype=float),
        "v_final": np.asarray(ocp_cfg.v_final, dtype=float),
        "d": float(cfg.d),
        "mass_drone": float(cfg.mass_d),
        "mass_box": float(cfg.mass_b),
        "inertia": float(cfg.inertia),
    }

    for field in ("lambda_normal", "Lambda_normal", "y_gap", "h"):
        try:
            val = solver.get_full(field)
        except Exception:
            val = None
        if val is not None:
            payload[field] = np.asarray(val, dtype=float)

    if stats is not None:
        payload["converged"] = int(bool(stats.get("converged", False)))
        if "wall_time_total" in stats:
            payload["wall_time_total"] = float(stats["wall_time_total"])
    else:
        payload["converged"] = -1  # unknown

    np.savez_compressed(path, **payload)
    print(f"Saved OCP solution to {path}")
    return path

def load_solution(path=None):
    """
    Load a previously saved OCP solution.

    Returns an ``np.lib.npyio.NpzFile`` (dict-like). Use ``with load_solution() as sol:``
    or call ``sol.close()`` when finished. Example::

        sol = load_solution()
        x, u, t = sol["x"], sol["u"], sol["t"]
        print(float(sol["objective"]), bool(sol["converged"]))
        sol.close()
    """
    path = Path(path) if path is not None else DEFAULT_SOLUTION_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved solution at {path}. Run run_drone_box_example.py once to create it."
        )
    return np.load(path)

def main():
    sol = load_solution()
    cfg = DroneBoxConfig(d=float(sol["d"]))
    x_ref_full = np.asarray(sol["x_ref_full"], dtype=float)
    max_thrust = float(sol["max_thrust"])
    u_res = np.asarray(sol["u"], dtype=float)
    

    # print(f"Loaded solution: objective={float(sol['objective']):.4f}, "
    #       f"converged={bool(sol['converged'])}")

    # plots.plot_xz_path(
    #     sol["x"], x_ref_full, cfg,
    #     save_path=os.path.join(results_path, "xz_path.png"),
    # )
    # plots.plot_thrusts(
    #     sol["u"], sol["t_u"], max_thrust,
    #     save_path=os.path.join(results_path, "thrusts.png"),
    # )
    # plots.plot_contacts(
    #     sol["t_full"], sol["x_full"], sol["t_lambda"], sol["lambda_normal"],
    #     save_path=os.path.join(results_path, "contacts.png"),
    # )
    # plots.animate_flight(
    #     sol["x"], sol["t"], x_ref_full, cfg,
    #     save_path=os.path.join(results_path, "drone_flight.gif"),
    #     show=False,
    # )

    sol.close()
    # plt.show()
    print("u_res: ", u_res) 
    print("u_res shape: ", u_res.shape)
    # print("t_res: ", sol["t"])
    # print("t_u_res: ", sol["t_u"])
    # print("t_lambda_res: ", sol["t_lambda"])
    # print("lambda_normal_res: ", sol["lambda_normal"])
    # print("t_full_res: ", sol["t_full"])
    # print("x_full_res: ", sol["x_full"])
    # print("t_lambda_full_res: ", sol["t_lambda_full"])
    # print("x_ref_full: ", x_ref_full)

if __name__ == "__main__":
    main()
