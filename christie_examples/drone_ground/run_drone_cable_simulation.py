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

from drone_cable_model import DroneCableConfig, DroneCableOCPConfig
from drone_cable_ocp import simulate_drone_cable_ocp
from drone_cable_solution import load_solution
import drone_cable_plot as plots

def main():
    cfg = DroneCableConfig()
    ocp_cfg = DroneCableOCPConfig()

    # Load the OCP solution
    loaded_solution = load_solution(DEFAULT_SOLUTION_PATH)
    x_ocp = np.asarray(loaded_solution["x"], dtype=float)
    t_ocp = np.asarray(loaded_solution["t"], dtype=float)
    x_ref_full = np.asarray(loaded_solution["x_ref_full"], dtype=float)

    # Simulate the OCP result
    t_sim, x_sim = simulate_drone_cable_ocp(DEFAULT_SOLUTION_PATH, cfg, ocp_cfg)

    final_err = np.abs(x_ocp[-1] - x_sim[-1])
    sim_label = f"Simulated (M={ocp_cfg.N_FE_sim})"

    print("=" * 70)
    print(f"OCP vs. finer re-simulation (M = {ocp_cfg.N_FE_sim} sub-steps per interval, fixed step)")
    print("=" * 70)
    print(f"OCP final state:          {x_ocp[-1]}")
    print(f"Simulated final state:    {x_sim[-1]}")
    print(f"final-state error:        {final_err}")
    print(f"max final-state error:    {final_err.max():.4e}")
    print("-" * 70)
    print("Feasibility of the SIMULATED trajectory (should hold just as well as the OCP's own):")
    print(f"  min ground gap (p_z >= 0):                   {x_sim[:, 1].min(): .3e} m")
    cable_gap_sim = cfg.cable_length - np.hypot(x_sim[:, 0], x_sim[:, 1])
    print(f"  min cable gap (cable_length - dist >= 0):    {cable_gap_sim.min(): .3e} m")
    print("=" * 70)

    nosnoc.latexify_plot()

    # Side-by-side XZ paths (spatial compare, same style as xz_path.png).
    plots.plot_xz_path_compare(
        x_ocp, x_sim, x_ref_full, cfg,
        sim_label=sim_label,
        save_path=os.path.join(results_path, f"xz_path_ocp_vs_sim_{ocp_cfg.N_FE_sim}_use_fesd.png"),
    )

    # Time-series compare on each trajectory's own grid.
    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    axes[0].plot(t_ocp, x_ocp[:, 0], "-", label="OCP")
    axes[0].plot(t_sim, x_sim[:, 0], "--", label=sim_label)
    axes[0].set_ylabel("$p_x$ [m]")
    axes[0].set_title("OCP result vs. finer re-simulation")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_ocp, x_ocp[:, 1], "-", label="OCP")
    axes[1].plot(t_sim, x_sim[:, 1], "--", label=sim_label)
    axes[1].set_ylabel("$p_z$ [m]")
    axes[1].set_xlabel("$t$ [s]")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    save_path = os.path.join(results_path, f"ocp_vs_simulation_{ocp_cfg.N_FE_sim}_use_fesd.png")
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.show()


if __name__ == "__main__":
    main()
