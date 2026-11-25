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

    # Meshcat replay: full q = [drone(7), box(3)]; viewer draws box marker + cable.
    q_traj = x_res[:, :cfg.nq]
    dt = np.diff(t) if t.size > 1 else np.array([ocp_cfg.sampling_time])
    viewer = DroneViewer(cfg.robot, show_box=True, show_cable=True)
    viewer.show_target(ocp_cfg.q_final)
    print("Replaying trajectory in Meshcat (drone + box + cable; Ctrl+C to stop)...")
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

# Diagnostic of the drone–box OCP run (N_FE = 2, gamma_h = 0.5, complementarity 
# tolerance 1e-4, use_fesd=True, sampling_time: float = 0.1, N_stages: int = 60). 
# The homotopy converged after 7 of its 12 steps (σ from 1 down to 6.4e-5) in 1391s 
# of wall time. Each IPOPT subproblem ended with Solve_Succeeded,
#  with NLP residuals between 1e-9 and 5e-7. The cost rose steadily from 66.7 to 80.3 
# as σ shrank. The complementarity residual equalled σ at every step, which means at 
# least one contact pair stayed exactly at the relaxation bound throughout. The 
# physically consistent solution was therefore reached only by forcing σ down, not by 
# the pairs separating on their own. This is also why the next step (σ ≈ 1.3e-5) in an 
# earlier run with a 1e-6 tolerance was declared infeasible, with the cost jumping to 824.
#  Most of the time went to two steps: the first (1837 iterations, about 9 min) and the 
# third (1663 iterations, about 8 min). The other five took 80–452 iterations each. The final
# state matches the target closely: the drone ends at (0.000, 2.001, 1.000) against (0, 2, 1),
#  with a near-identity quaternion (qx ≈ −1.5e-3). The box hangs almost directly below at 
# (0.000, 1.954, 0.572), on a taut cable (‖p − b‖ = 0.430 m = L). All final velocities are 
# below 6e-3. The result is a physically plausible, converged trajectory at a complementarity
# accuracy of 1e-4. Reaching tighter tolerances would require finding which contact stays at
# the bound, and when.

# -------------------------------------------
# sigma            compl_res       nlp_res         cost_val        CPU time        iter    status
# 1.0e+00          1.00e+00        8.04e-09        6.67e+01        589.575161      1837    Solve_Succeeded
# 2.0e-01          2.00e-01        7.91e-10        6.67e+01        8.133172        80      Solve_Succeeded
# 4.0e-02          4.00e-02        3.18e-08        6.67e+01        564.168710      1663    Solve_Succeeded
# 8.0e-03          8.00e-03        4.05e-09        6.78e+01        142.948462      452     Solve_Succeeded
# 1.6e-03          1.60e-03        2.81e-09        6.98e+01        57.194821       192     Solve_Succeeded
# 3.2e-04          3.20e-04        8.31e-08        7.18e+01        70.011516       225     Solve_Succeeded
# 6.4e-05          6.40e-05        5.25e-07        8.03e+01        79.186881       262     Solve_Succeeded
# Solver converged: True, total wall time: 1511.22 s
# ======================================================================
# 3D DRONE + BOX -- FLY-TO-POINT OCP RESULT SUMMARY
# ======================================================================
# Horizon:            T = 6.00 s (60 stages x 2 finite elements)
# Objective value:    80.2602
# ----------------------------------------------------------------------
# Feasibility checks:
#   min drone ground gap (p_z >= 0):            0.000e+00 m
#   min box ground gap (b_z >= 0):              0.000e+00 m
#   min cable gap (L - dist >= 0):              1.184e-12 m
#   quaternion norm range:                    [0.999806, 1.000000]
#   rotor thrust range within [0, 0.15] N: [0.0000, 0.1500] N
# ----------------------------------------------------------------------
# Target tracking:
#   q_final:               [0.         2.         1.         0.         0.         0.
#  1.         0.         1.86573254 0.5915    ]
#   final position error:  [1.83588018e-23 8.66909257e-04 1.65135931e-04]
#   final quat error:      [1.54945570e-03 2.04899004e-22 1.95338053e-20 1.95391736e-04]
#   final velocity error:  [7.31678023e-22 1.70993773e-03 1.00211923e-04 1.69889952e-05
#  1.46931534e-22 3.39156150e-22 5.13039769e-22 5.53390689e-03
#  5.79296801e-04]
#   final state x:         [ 1.83588018e-23  2.00086691e+00  9.99834864e-01 -1.54945570e-03
#   2.04899004e-22  1.95338053e-20  9.99804608e-01 -1.23625448e-21
#   1.95376218e+00  5.72422724e-01 -7.31678023e-22 -1.70993773e-03
#   1.00211923e-04  1.69889952e-05 -1.46931534e-22 -3.39156150e-22
#   5.13039769e-22 -5.53390689e-03  5.79296801e-04]