"""
Planar drone-towing-a-box OCP example (no obstacles) -- solve and report.

Run this file directly:

    python run_drone_box_example.py

It builds the drone+box `nosnoc.model.Cls` (`drone_box_model.py`), solves the OCP with
`nosnoc.OcpSolver` (`drone_box_ocp.py`), prints a labeled summary of the result, and
saves the XZ path, thrusts, contacts, and flight GIF figures.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

local_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(local_path)
results_path = os.path.join(local_path, "results")
os.makedirs(results_path, exist_ok=True)

from drone_box_model import DroneBoxConfig, DroneBoxOCPConfig
from drone_box_ocp import solve_drone_box_ocp

from drone_box_solution import save_solution
from drone_box_plot import _lambda_time_grid
import drone_box_plot as plots


def print_summary(solver, x_ref_full, cfg: DroneBoxConfig, ocp_cfg: DroneBoxOCPConfig):
    x_res = solver.get("x")
    u_res = solver.get("u")
    objective = float(np.asarray(solver.get_objective()).item())

    drone_ground_gap = x_res[:, 1]
    box_ground_gap = x_res[:, 4]
    diff = x_res[:, 0:2] - x_res[:, 3:5]
    cable_dist = np.hypot(diff[:, 0], diff[:, 1])
    cable_gap = cfg.cable_length - cable_dist

    box_final_err = np.abs(x_res[-1, 3:5] - ocp_cfg.x_final[3:5])
    box_final_v_err = np.abs(x_res[-1, 8:10] - ocp_cfg.v_final[3:5])

    print("=" * 70)
    print("DRONE-TOWING-A-BOX OCP -- RESULT SUMMARY")
    print("=" * 70)
    print(f"Horizon:            T = {ocp_cfg.N_stages * ocp_cfg.sampling_time:.2f} s "
          f"({ocp_cfg.N_stages} stages x {ocp_cfg.N_finite_elements} finite elements)")
    print(f"Objective value:    {objective:.4f}")
    print("-" * 70)
    print("Feasibility checks (all should hold to solver tolerance):")
    print(f"  min drone-ground gap (p_z >= 0):                {drone_ground_gap.min(): .3e} m")
    print(f"  min box-ground gap   (b_z >= 0):                {box_ground_gap.min(): .3e} m")
    print(f"  min cable gap (cable_length - dist >= 0):       {cable_gap.min(): .3e} m")
    print(f"  max cable stretch used (dist / L):              {cable_dist.max() / cfg.cable_length: .3f}")
    print(f"  rotor thrust range within [0, {ocp_cfg.max_thrust:.1f}] N:        "
          f"[{u_res.min():.3f}, {u_res.max():.3f}] N")
    print("-" * 70)
    print("Box target tracking:")
    print(f"  box target (b_x, b_z):                 {ocp_cfg.x_final[3:5]}")
    print(f"  final box position error (b_x, b_z):   {box_final_err}")
    print(f"  final box velocity error (v_bx, v_bz): {box_final_v_err}")
    print(f"  final state (p_x, p_z, pitch, b_x, b_z, v_x, v_z, v_pitch, v_bx, v_bz):")
    print(f"    {x_res[-1]}")
    print("=" * 70)


def main():
    cfg = DroneBoxConfig()
    ocp_cfg = DroneBoxOCPConfig()

    solver, x_ref_full, stats = solve_drone_box_ocp(cfg, ocp_cfg)
    print_summary(solver, x_ref_full, cfg, ocp_cfg)

    save_solution(
        solver, x_ref_full, cfg, ocp_cfg, stats=stats,
        path=os.path.join(results_path, "drone_ocp_solution.npz"),
    )

    t_full = solver.get_time_grid_full()
    x_full = solver.get_full("x")

    plots.plot_xz_path(
        solver.get("x"), x_ref_full, cfg,
        x_final=ocp_cfg.x_final,
        save_path=os.path.join(results_path, "xz_path.png"),
    )
    plots.plot_thrusts(
        solver.get("u"), solver.get_control_grid(), ocp_cfg.max_thrust,
        save_path=os.path.join(results_path, "thrusts.png"),
    )
    plots.plot_contacts(
        t_full, x_full,
        _lambda_time_grid(solver), solver.get_full("lambda_normal"),
        cfg=cfg,
        save_path=os.path.join(results_path, "contacts.png"),
    )
    plots.animate_flight(
        solver.get("x"), solver.get_time_grid(), x_ref_full, cfg,
        x_final=ocp_cfg.x_final,
        save_path=os.path.join(results_path, "drone_flight.gif"),
        show=False,
    )

    plt.show()


if __name__ == "__main__":
    main()
