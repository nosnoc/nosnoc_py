"""
3D free-flyer Crazyflie fly-to-point OCP -- solve, report, plot, Meshcat.

Run:

    python run_drone_3d_example.py

Requires an environment with nosnoc + Pinocchio (+ Meshcat).
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

local_path = os.path.dirname(os.path.realpath(__file__))
helpful_path = os.path.join(local_path, "helpful_code")
sys.path.append(local_path)
sys.path.append(helpful_path)
results_path = os.path.join(local_path, "results")
os.makedirs(results_path, exist_ok=True)

from drone_3D_model import Drone3DConfig, Drone3DOCPConfig
from drone_3D_ocp import solve_drone_3d_ocp
from drone_3D_solution import save_solution, _lambda_time_grid
import drone_3D_plot as plots
from drone_3D_visualize import DroneViewer


def print_summary(solver, cfg: Drone3DConfig, ocp_cfg: Drone3DOCPConfig):
    x_res = np.asarray(solver.get("x"), dtype=float)
    u_res = np.asarray(solver.get("u"), dtype=float)
    objective = float(np.asarray(solver.get_objective()).item())

    nq = cfg.nq
    q_res = x_res[:, :nq]
    v_res = x_res[:, nq:]
    ground_gap = q_res[:, 2]
    box_gap = q_res[:, 9]
    cable_gap = cfg.cable_length - np.linalg.norm(q_res[:, 0:3] - q_res[:, 7:10], axis=1)
    quat_norm = np.linalg.norm(q_res[:, 3:7], axis=1)
    pos_err = np.abs(q_res[-1, 0:3] - ocp_cfg.q_final[0:3])
    quat_err = np.abs(q_res[-1, 3:7] - ocp_cfg.q_final[3:7])
    vel_err = np.abs(v_res[-1] - ocp_cfg.v_final)

    print("=" * 70)
    print("3D DRONE + BOX -- FLY-TO-POINT OCP RESULT SUMMARY")
    print("=" * 70)
    print(f"Horizon:            T = {ocp_cfg.N_stages * ocp_cfg.sampling_time:.2f} s "
          f"({ocp_cfg.N_stages} stages x {ocp_cfg.N_finite_elements} finite elements)")
    print(f"Objective value:    {objective:.4f}")
    print("-" * 70)
    print("Feasibility checks:")
    print(f"  min drone ground gap (p_z >= 0):           {ground_gap.min(): .3e} m")
    print(f"  min box ground gap (b_z >= 0):             {box_gap.min(): .3e} m")
    print(f"  min cable gap (L - dist >= 0):             {cable_gap.min(): .3e} m")
    print(f"  quaternion norm range:                    "
          f"[{quat_norm.min():.6f}, {quat_norm.max():.6f}]")
    print(f"  rotor thrust range within [0, {cfg.max_thrust:.2f}] N: "
          f"[{u_res.min():.4f}, {u_res.max():.4f}] N")
    print("-" * 70)
    print("Target tracking:")
    print(f"  q_final:               {ocp_cfg.q_final}")
    print(f"  final position error:  {pos_err}")
    print(f"  final quat error:      {quat_err}")
    print(f"  final velocity error:  {vel_err}")
    print(f"  final state x:         {x_res[-1]}")
    print("=" * 70)


def main():
    cfg = Drone3DConfig()
    ocp_cfg = Drone3DOCPConfig()

    solver, x_guess, stats = solve_drone_3d_ocp(cfg, ocp_cfg)
    print_summary(solver, cfg, ocp_cfg)

    save_solution(
        solver, x_guess=x_guess, cfg=cfg, ocp_cfg=ocp_cfg, stats=stats,
        path=os.path.join(results_path, "drone_ocp_solution.npz"),
    )

    x_res = np.asarray(solver.get("x"), dtype=float)
    t = np.asarray(solver.get_time_grid(), dtype=float)
    t_full = np.asarray(solver.get_time_grid_full(), dtype=float)
    x_full = np.asarray(solver.get_full("x"), dtype=float)
    u_res = np.asarray(solver.get("u"), dtype=float)
    t_u = np.asarray(solver.get_control_grid(), dtype=float)

    plots.plot_xyz_path(
        x_res, q_final=ocp_cfg.q_final,
        save_path=os.path.join(results_path, "xyz_path.png"),
    )
    plots.plot_state_timeseries(
        t, x_res, q_final=ocp_cfg.q_final,
        save_path=os.path.join(results_path, "state_timeseries.png"),
    )
    plots.plot_thrusts(
        u_res, t_u, cfg.max_thrust,
        save_path=os.path.join(results_path, "thrusts.png"),
    )
    try:
        lam = solver.get_full("lambda_normal")
        plots.plot_contacts(
            t_full, x_full, _lambda_time_grid(solver), lam,
            cable_length=cfg.cable_length,
            save_path=os.path.join(results_path, "contacts.png"),
        )
    except Exception as exc:
        print(f"Skipping contact plot ({exc})")

    plt.show(block=False)

    # Meshcat replay of the free-flyer (drone) configurations only — box is not in the URDF.
    q_traj = x_res[:, :cfg.robot.n_q]
    dt = np.diff(t) if t.size > 1 else np.array([ocp_cfg.sampling_time])
    viewer = DroneViewer(cfg.robot)
    viewer.show_target(ocp_cfg.q_final[:cfg.robot.n_q])
    print("Replaying trajectory in Meshcat (Ctrl+C to stop)...")
    try:
        viewer.play(q_traj, dt, loop=False, realtime=True)
        try:
            again = input("Replay in a loop? [y/N] ").strip().lower()
        except EOFError:
            again = ""
        if again in ("y", "yes"):
            viewer.play(q_traj, dt, loop=True, realtime=True)
    except KeyboardInterrupt:
        print("\nStopped Meshcat playback.")
    finally:
        try:
            input("Press Enter to close Meshcat...")
        except EOFError:
            pass
        viewer.close()

    plt.show()


if __name__ == "__main__":
    main()
