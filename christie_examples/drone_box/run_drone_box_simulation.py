"""
Validate the drone_ground OCP result with nosnoc's built-in Integrator.
    - Load the OCP solution saved
    - Simulate the OCP result
    - Compare the two trajectories
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

local_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(local_path)
results_path = os.path.join(local_path, "results")
os.makedirs(results_path, exist_ok=True)

LOCAL_PATH = Path(__file__).resolve().parent
RESULTS_PATH = LOCAL_PATH / "results"
DEFAULT_SOLUTION_PATH = RESULTS_PATH / "drone_ocp_solution.npz"


import nosnoc

from drone_box_model import (
    DroneBoxConfig, DroneBoxOCPConfig,
    ellipse_params_bottom, ellipse_params_top, _outside_ellipse_expr,
)
from drone_box_ocp import simulate_drone_box_ocp
from drone_box_solution import load_solution
import drone_box_plot as plots


def _min_clearances(x, cfg: DroneBoxConfig):
    cx_b, cz_b, a_b, b_b = ellipse_params_bottom(cfg)
    cx_t, cz_t, a_t, b_t = ellipse_params_top(cfg)
    return np.array([
        float(np.asarray(_outside_ellipse_expr(x[:, 0], x[:, 1], cx_b, cz_b, a_b, b_b)).min()),
        float(np.asarray(_outside_ellipse_expr(x[:, 3], x[:, 4], cx_b, cz_b, a_b, b_b)).min()),
        float(np.asarray(_outside_ellipse_expr(x[:, 0], x[:, 1], cx_t, cz_t, a_t, b_t)).min()),
        float(np.asarray(_outside_ellipse_expr(x[:, 3], x[:, 4], cx_t, cz_t, a_t, b_t)).min()),
    ])


def main():
    cfg = DroneBoxConfig()
    ocp_cfg = DroneBoxOCPConfig()

    loaded_solution = load_solution(DEFAULT_SOLUTION_PATH)
    x_ocp = np.asarray(loaded_solution["x"], dtype=float)
    t_ocp = np.asarray(loaded_solution["t"], dtype=float)
    x_ref_full = np.asarray(loaded_solution["x_ref_full"], dtype=float)
    x_final = (
        np.asarray(loaded_solution["x_final"], dtype=float)
        if "x_final" in loaded_solution.files
        else ocp_cfg.x_final
    )

    t_sim, x_sim = simulate_drone_box_ocp(DEFAULT_SOLUTION_PATH, cfg, ocp_cfg)

    final_err = np.abs(x_ocp[-1] - x_sim[-1])
    box_final_err = np.abs(x_sim[-1, 3:5] - x_final[3:5])
    sim_label = f"Simulated (M={ocp_cfg.N_FE_sim})"

    diff_sim = x_sim[:, 0:2] - x_sim[:, 3:5]
    cable_dist_sim = np.hypot(diff_sim[:, 0], diff_sim[:, 1])
    cable_gap_sim = cfg.cable_length - cable_dist_sim
    clearances_sim = _min_clearances(x_sim, cfg)

    print("=" * 70)
    print(f"OCP vs. finer re-simulation (M = {ocp_cfg.N_FE_sim} sub-steps per interval)")
    print("=" * 70)
    print(f"OCP final state:          {x_ocp[-1]}")
    print(f"Simulated final state:    {x_sim[-1]}")
    print(f"final-state error:        {final_err}")
    print(f"max final-state error:    {final_err.max():.4e}")
    print(f"sim box target error (b_x, b_z): {box_final_err}")
    print("-" * 70)
    print("Feasibility of the SIMULATED trajectory:")
    print(f"  min drone-ground gap (p_z >= 0):             {x_sim[:, 1].min(): .3e} m")
    print(f"  min box-ground gap   (b_z >= 0):             {x_sim[:, 4].min(): .3e} m")
    print(f"  min cable gap (cable_length - dist >= 0):    {cable_gap_sim.min(): .3e} m")
    print(f"  max cable stretch used (dist / L):           {cable_dist_sim.max() / cfg.cable_length: .3f}")
    print(f"  min obstacle clearance (>= 0, all 4):       {clearances_sim.min(): .3e}")
    for label, val in zip(
        ("drone vs bottom", "box vs bottom", "drone vs top", "box vs top"),
        clearances_sim,
    ):
        print(f"    {label:18s}: {val: .3e}")
    print("=" * 70)

    nosnoc.latexify_plot()

    plots.plot_xz_path_compare(
        x_ocp, x_sim, x_ref_full, cfg,
        x_final=x_final,
        sim_label=sim_label,
        save_path=os.path.join(results_path, f"xz_path_ocp_vs_sim_{ocp_cfg.N_FE_sim}_use_fesd.png"),
    )

    # Time-series compare: drone (p_x, p_z) and box (b_x, b_z).
    fig, axes = plt.subplots(4, 1, figsize=(7, 10), sharex=True)
    series = (
        (0, "$p_x$ [m]", "Drone $p_x$"),
        (1, "$p_z$ [m]", "Drone $p_z$"),
        (3, "$b_x$ [m]", "Box $b_x$"),
        (4, "$b_z$ [m]", "Box $b_z$"),
    )
    for ax, (idx, ylabel, title) in zip(axes, series):
        ax.plot(t_ocp, x_ocp[:, idx], "-", label="OCP")
        ax.plot(t_sim, x_sim[:, idx], "--", label=sim_label)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_title("OCP result vs. finer re-simulation")
    axes[-1].set_xlabel("$t$ [s]")

    fig.tight_layout()
    save_path = os.path.join(results_path, f"ocp_vs_simulation_{ocp_cfg.N_FE_sim}_use_fesd.png")
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.show()


if __name__ == "__main__":
    main()
