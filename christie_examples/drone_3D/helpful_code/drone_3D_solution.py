"""
Save / load the 3D free-flyer drone OCP solution as a compressed ``.npz``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HELPFUL_PATH = Path(__file__).resolve().parent
DRONE_3D_PATH = HELPFUL_PATH.parent
RESULTS_PATH = DRONE_3D_PATH / "results"
DEFAULT_SOLUTION_PATH = RESULTS_PATH / "drone_ocp_solution.npz"

sys.path.insert(0, str(DRONE_3D_PATH))

from drone_3D_model import Drone3DConfig, Drone3DOCPConfig  # noqa: E402


def _lambda_time_grid(solver):
    """
    Time of every RK stage point, in the same flattened
    (stage, finite-element, RK-stage) order as ``solver.get_full('lambda_normal')``.
    """
    opts = solver.opts
    h = solver._fe_lengths()
    c = solver.dtp.rk.colloc_points()
    t, t_start = [], 0.0
    for jj in range(len(h)):
        for kk in range(opts.n_s):
            t.append(t_start + c[kk] * h[jj])
        t_start += h[jj]
    return np.array(t)


def save_solution(
    solver,
    x_guess=None,
    cfg: Drone3DConfig = None,
    ocp_cfg: Drone3DOCPConfig = None,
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
      x_guess           -- warm-start trajectory (optional)
      q_final, v_final, x_init, ...
      objective, converged, wall_time_total
    """
    cfg = cfg or Drone3DConfig()
    ocp_cfg = ocp_cfg or Drone3DOCPConfig()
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
        "objective": float(np.asarray(solver.get_objective()).item()),
        "sampling_time": float(ocp_cfg.sampling_time),
        "N_stages": int(ocp_cfg.N_stages),
        "N_FE": int(ocp_cfg.N_finite_elements),
        "n_s": int(ocp_cfg.n_s),
        "max_thrust": float(cfg.max_thrust),
        "mass": float(cfg.mass),
        "prop_xy": float(cfg.prop_xy),
        "torque_coeff": float(cfg.torque_coeff),
        "arm": float(cfg.arm),
        "x_init": np.asarray(ocp_cfg.x_init, dtype=float),
        "x_final": np.asarray(ocp_cfg.x_final, dtype=float),
        "q_init": np.asarray(ocp_cfg.q_init, dtype=float),
        "q_final": np.asarray(ocp_cfg.q_final, dtype=float),
        "v_init": np.asarray(ocp_cfg.v_init, dtype=float),
        "v_final": np.asarray(ocp_cfg.v_final, dtype=float),
    }
    if x_guess is not None:
        payload["x_guess"] = np.asarray(x_guess, dtype=float)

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
    or call ``sol.close()`` when finished.
    """
    path = Path(path) if path is not None else DEFAULT_SOLUTION_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved solution at {path}. Solve the 3D drone OCP once to create it."
        )
    return np.load(path)


def main():
    sol = load_solution()
    u_res = np.asarray(sol["u"], dtype=float)
    print(f"objective={float(sol['objective']):.4f}, converged={bool(sol['converged'])}")
    print(f"u shape: {u_res.shape}")
    print(f"q_final: {np.asarray(sol['q_final'])}")
    sol.close()


if __name__ == "__main__":
    main()
