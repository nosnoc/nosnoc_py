"""
Open-loop fine-grid replay of a saved closed-loop MPC control sequence
(``drone_ground``).

Loads ``results_mpc/drone_mpc_solution.npz``, applies the recorded ``u`` once
through a FESD integrator with a finer ``N_FE_sim`` than the plant used in the
MPC loop, and compares that trajectory to the closed-loop plant states.

Run::

    python run_drone_cable_mpc_simulation.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

local_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(local_path)
results_path = os.path.join(local_path, "results_mpc")
os.makedirs(results_path, exist_ok=True)

DEFAULT_MPC_SOLUTION_PATH = Path(results_path) / "drone_mpc_solution.npz"

import nosnoc

from drone_cable_model import (
    DroneCableConfig,
    DroneCableOCPConfig,
    build_drone_cable_model_sim,
)
import drone_cable_plot as plots

def load_mpc_solution(path: str | Path | None = None):
    path = Path(path) if path is not None else DEFAULT_MPC_SOLUTION_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved MPC solution at {path}. Run drone_cable_mpc.py first."
        )
    return np.load(path)

def get_sim_options(ocp_cfg: DroneCableOCPConfig) -> nosnoc.Options:
    """One-stage plant options; ``N_finite_elements`` sets the fine grid."""
    return nosnoc.Options(
        T=1,
        N_stages=1,
        N_finite_elements=ocp_cfg.N_FE_sim,
        n_s=ocp_cfg.n_s,
        rk_scheme=nosnoc.RKScheme.RADAU_IIA,
        use_fesd=True,
        step_equilibration=nosnoc.StepEquilibrationMode.HEURISTIC_MEAN,
        cls_discretization=nosnoc.ClsDiscretization.FESD_J,
        cross_comp_mode=nosnoc.CrossComplementarityMode.FE_FE,
        no_initial_impacts=True,
        print_level=ocp_cfg.print_level,
    )

def get_integrator_options(
    N_sim: int,
    sampling_time: float,
    ocp_cfg: DroneCableOCPConfig,
) -> nosnoc.FESDIntegratorOptions:
    solver_opts = nosnoc.mpccsol.plugins.reg_homotopy.RegHomotopyOptions()
    solver_opts.homotopy_update_slope = ocp_cfg.homotopy_update_slope
    solver_opts.N_homotopy = ocp_cfg.N_homotopy
    solver_opts.complementarity_tol = ocp_cfg.complementarity_tol
    solver_opts.print_level = ocp_cfg.print_level
    return nosnoc.FESDIntegratorOptions(
        T_sim=N_sim * sampling_time,
        N_sim=N_sim,
        solver_opts=solver_opts,
        print_level=ocp_cfg.print_level,
    )

def simulate_mpc_open_loop(
    sol_path: str | Path | None = None,
    cfg: DroneCableConfig | None = None,
    ocp_cfg: DroneCableOCPConfig | None = None,
    N_FE_sim: int | None = None,
):
    """
    Replay saved MPC controls open-loop on an FESD grid.
    """
    cfg = cfg or DroneCableConfig()
    ocp_cfg = ocp_cfg or DroneCableOCPConfig()

    if N_FE_sim is not None:
        ocp_cfg.N_FE_sim = int(N_FE_sim)

    sol = load_mpc_solution(sol_path)
    u_res = np.asarray(sol["u"], dtype=float)
    sampling_time = (
        float(sol["sampling_time"]) if "sampling_time" in sol.files
        else ocp_cfg.sampling_time
    )
    N_sim = int(sol["N_mpc"]) if "N_mpc" in sol.files else u_res.shape[0]

    if u_res.shape[0] != N_sim:
        raise ValueError(
            f"u has {u_res.shape[0]} rows but N_mpc={N_sim}; refusing to simulate."
        )

    ocp_cfg.N_stages = N_sim
    ocp_cfg.sampling_time = sampling_time

    x0 = np.concatenate([ocp_cfg.x_init, ocp_cfg.v_init])
    model = build_drone_cable_model_sim(cfg, ocp_cfg)
    opts = get_sim_options(ocp_cfg)
    integrator_opts = get_integrator_options(N_sim, sampling_time, ocp_cfg)
    integrator = nosnoc.Integrator(model, opts, integrator_opts)

    print(f"Open-loop replay: N_sim={N_sim}, dt={sampling_time}, "
          f"N_FE_sim={ocp_cfg.N_FE_sim}, T={N_sim * sampling_time:.2f} s")
    t_sim, x_sim, _t_full, _x_full = integrator.simulate(x0=x0, u=u_res)
    sol.close()
    return np.asarray(t_sim, dtype=float), np.asarray(x_sim, dtype=float)


def main():
    cfg = DroneCableConfig()
    # Finer than MPC plant (N_FE_sim=4).
    ocp_cfg = DroneCableOCPConfig(N_FE_sim=8, print_level=1)

    sol = load_mpc_solution()
    x_mpc = np.asarray(sol["x"], dtype=float)
    t_mpc = np.asarray(sol["t"], dtype=float)
    x_ref = np.asarray(sol["x_ref_mission"], dtype=float)
    n_fe_plant = int(sol["N_FE_sim"]) if "N_FE_sim" in sol.files else -1
    sol.close()

    t_sim, x_sim = simulate_mpc_open_loop(
        DEFAULT_MPC_SOLUTION_PATH, cfg, ocp_cfg,
    )

    final_err = np.abs(x_mpc[-1] - x_sim[-1])
    sim_label = f"Open-loop sim (M={ocp_cfg.N_FE_sim})"

    print("=" * 70)
    print("MPC closed-loop plant vs. open-loop finer re-simulation")
    print("=" * 70)
    print(f"Plant N_FE_sim (from save): {n_fe_plant}")
    print(f"Replay N_FE_sim:            {ocp_cfg.N_FE_sim}")
    print(f"MPC final state:            {x_mpc[-1]}")
    print(f"Simulated final state:      {x_sim[-1]}")
    print(f"final-state error:          {final_err}")
    print(f"max final-state error:      {final_err.max():.4e}")
    print("-" * 70)
    print("Feasibility of the SIMULATED trajectory:")
    print(f"  min ground gap (p_z >= 0):                {x_sim[:, 1].min(): .3e} m")
    cable_gap_sim = cfg.cable_length - np.hypot(x_sim[:, 0], x_sim[:, 1])
    print(f"  min cable gap (L - dist >= 0):            {cable_gap_sim.min(): .3e} m")
    print("=" * 70)

    nosnoc.latexify_plot()

    plots.plot_xz_path_compare(
        x_mpc, x_sim, x_ref, cfg,
        sim_label=sim_label,
        save_path=os.path.join(
            results_path, f"mpc_xz_path_vs_sim_{ocp_cfg.N_FE_sim}.png",
        ),
    )

    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    axes[0].plot(t_mpc, x_mpc[:, 0], "-", label="MPC plant")
    axes[0].plot(t_sim, x_sim[:, 0], "--", label=sim_label)
    axes[0].set_ylabel("$p_x$ [m]")
    axes[0].set_title("MPC plant vs. open-loop finer re-simulation")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_mpc, x_mpc[:, 1], "-", label="MPC plant")
    axes[1].plot(t_sim, x_sim[:, 1], "--", label=sim_label)
    axes[1].set_ylabel("$p_z$ [m]")
    axes[1].set_xlabel("$t$ [s]")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    save_path = os.path.join(
        results_path, f"mpc_vs_simulation_{ocp_cfg.N_FE_sim}.png",
    )
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.show()


if __name__ == "__main__":
    main()
